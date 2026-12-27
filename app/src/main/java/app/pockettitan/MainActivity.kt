package app.pockettitan

import android.animation.ValueAnimator
import android.app.Activity
import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.pm.ActivityInfo
import android.content.res.ColorStateList
import android.content.res.Configuration
import android.graphics.Color
import android.graphics.Insets
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import android.os.Bundle
import android.text.Editable
import android.text.InputType
import android.text.TextWatcher
import android.util.Log
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.view.WindowInsets
import android.view.WindowInsetsAnimation
import android.view.WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS
import android.view.WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS
import android.view.WindowManager
import android.view.animation.DecelerateInterpolator
import android.view.inputmethod.EditorInfo
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Space
import android.widget.TextView
import java.io.File
import java.util.concurrent.Executors
import kotlin.math.roundToInt

class MainActivity : Activity() {
    private val worker = Executors.newSingleThreadExecutor()
    @Volatile private var engine: ChatEngine? = null
    private val prefs by lazy { getSharedPreferences("speed", MODE_PRIVATE) }
    private val model by lazy { File(getExternalFilesDir(null), "model.litertlm") }

    private lateinit var root: FrameLayout
    private lateinit var scroll: ScrollView
    private lateinit var log: LinearLayout
    private lateinit var shade: View
    private lateinit var plate: LinearLayout
    private lateinit var metal: Metal
    private lateinit var input: EditText
    private lateinit var status: TextView
    private lateinit var action: Button
    private lateinit var send: Button

    /** Everything on the screen can be built again from these, which happens after a change of theme or text size. */
    private val turns = ArrayList<Turn>()
    @Volatile private var problem: Pair<String, String>? = null // what is wrong, and what to do
    private var google = false // the fallback engine answers
    private var config = Configuration()

    private var jobs = 0 // that the worker still has to finish
    private var canStop = false
    @Volatile private var stopped = false
    @Volatile private var warmUp = 0 // which one may run; a new number ends the one before
    private var touched = false // the user scrolled since the last question
    private var follow = false // the end of the answer stays in sight
    private var following = false // it is being moved for that right now

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        @Suppress("DEPRECATION") window.setDecorFitsSystemWindows(false) // Android 15 and newer do that by themselves
        buildScreen()
        // A native GPU crash kills the app, so the mode being tried is saved first and marked failed here.
        prefs.getString(TRYING, null)?.let {
            prefs.edit().apply { if (lastExitWasCrash()) putFloat(it, 0f) }.remove(TRYING).commit()
        }
        if (BuildConfig.DEBUG && intent.getBooleanExtra("tune", false)) speedTest() else start()
    }

    private fun start() {
        problem = if (model.exists()) null else "The model file is missing" to
            "Copy the Gemma 4 E4B file to this place on the phone and name it model.litertlm. Then tap Try again.\n\n${model.parent}"
        showAll()
        if (problem == null) background("Loading the model") { load() }
    }

    /**
     * Some 4 s after an app came to the front, a Samsung phone cuts the GPU to 40% of its speed. It gives the rest back
     * once it saw the app keep the GPU busy for a few seconds. That happens here, so that the first answer is fast too.
     */
    override fun onResume() {
        super.onResume()
        val mine = ++warmUp
        val start = System.nanoTime()
        worker.execute {
            try {
                var slow = 0 // passes at 40% speed; the very first one is slow anyway
                while (warmUp == mine && System.nanoTime() - start < if (slow > 2) 12e9 else 7e9) {
                    val seconds = engine?.warmUp() ?: 0.0
                    if (seconds == 0.0 || slow > 2 && seconds < 0.14) break // heat alone makes it 0.135 at most
                    if (seconds > 0.14) slow++
                }
            } catch (e: Exception) {
                Log.e(TAG, "warm-up", e)
            }
        }
    }

    override fun onPause() {
        warmUp++
        super.onPause()
    }

    override fun onDestroy() {
        engine?.stop()
        worker.execute { engine?.close(); engine = null }
        worker.shutdown()
        super.onDestroy()
    }

    /** False when the user or system simply closed the app while a model was loading. */
    private fun lastExitWasCrash() = getSystemService(ActivityManager::class.java)
        .getHistoricalProcessExitReasons(null, 0, 1).firstOrNull()?.reason in setOf(
            ApplicationExitInfo.REASON_CRASH, ApplicationExitInfo.REASON_CRASH_NATIVE,
            ApplicationExitInfo.REASON_SIGNALED, ApplicationExitInfo.REASON_LOW_MEMORY)

    // The engine

    private fun open(mode: Mode): ChatEngine {
        engine?.close()
        engine = null
        prefs.edit().putString(TRYING, mode.name).commit()
        try {
            return when (mode) {
                Mode.TITAN -> TitanEngine(model, assets.open("e4b.recipe").use { it.readBytes() }, File(cacheDir, "shaders"))
                else -> TurboEngine(model.path, cacheDir.path, mode)
            }.also { engine = it }
        } finally {
            prefs.edit().remove(TRYING).commit()
        }
    }

    private fun load() {
        show("Loading the model")
        runOnUiThread { glow(1f, 1500) }
        val start = System.nanoTime()
        val measured = Mode.entries.filter { prefs.contains(it.name) }.associateWith { prefs.getFloat(it.name, 0f) }
        var error: Throwable? = null
        for (mode in loadOrder(measured)) {
            try {
                open(mode).newChat()
                // After a speed test Google's engines leave 2.1 GB here, which only they can use
                if (mode == Mode.TITAN) cacheDir.listFiles()?.filter { it.name.startsWith(model.name + "_") }?.forEach { it.delete() }
                Log.i(TAG, "READY ${mode.name} after %.1f s".format((System.nanoTime() - start) / 1e9))
                runOnUiThread { if (google != (mode != Mode.TITAN)) { google = !google; if (turns.isEmpty()) showAll() } }
                return
            } catch (e: Exception) {
                Log.e(TAG, "load ${mode.name}", e)
                error = e
            }
        }
        problem = "The model did not load" to (error?.message ?: "Every engine failed its last speed test.") + "\n\nTap Try again. If that does not help, restart the phone."
        runOnUiThread { showAll() }
    }

    private fun speedTest() {
        val turn = add(Turn("Speed test", results = LinkedHashMap()), action)
        glow(1f, 1500)
        background("Testing 1 of ${Mode.entries.size}", canStop = true) {
            fun ask(e: ChatEngine, prompt: String, tokens: Int): Speed {
                check(!stopped) { "Stopped" }
                e.newChat(greedy = true, maxTokens = tokens)
                return e.ask(prompt) { _, _ -> }
            }
            for (mode in Mode.entries) {
                if (stopped) break
                show("Testing ${mode.ordinal + 1} of ${Mode.entries.size}")
                val speed = try {
                    val e = open(mode)
                    prefs.edit().putString(TRYING, mode.name).commit()
                    ask(e, "Say hello.", 16) // warm-up, not counted
                    total(TEST_PROMPTS.map { prompt ->
                        ask(e, prompt, 128).also {
                            Log.i(TAG, "RUN ${mode.name} %.1f tok/s first=%.2fs n=%d ${e.lastDetails}"
                                .format(it.tokensPerSec, it.firstTokenSec, it.tokens))
                        }
                    })
                } catch (e: Exception) {
                    Log.e(TAG, "test ${mode.name}", e)
                    Speed(0, 0.0, 0.0)
                }
                if (stopped) { prefs.edit().remove(TRYING).commit(); break }
                prefs.edit().putFloat(mode.name, speed.tokensPerSec.toFloat()).remove(TRYING).commit()
                Log.i(TAG, "RESULT ${mode.name}: %.1f tokens/s, first token %.2f s".format(speed.tokensPerSec, speed.firstTokenSec))
                runOnUiThread { turn.results!![mode] = speed; turn.view?.showResults(running = !stopped) }
            }
            if (stopped) runOnUiThread { turn.note = "Stopped"; turn.view?.restore(running = false) }
            load()
            Log.i(TAG, "TUNE DONE")
        }
    }

    private fun ask(question: String, from: View) {
        if (from === input) input.text.clear()
        root.windowInsetsController?.hide(WindowInsets.Type.ime())
        input.clearFocus()
        val turn = add(Turn(question), from)
        background("Reading your question", canStop = true) {
            if (!stopped) try {
                show("Reading your question")
                val meter = Meter()
                val s = (engine ?: error(problem?.toList().orEmpty().joinToString(". "))).ask(question) { text, tokens ->
                    val news = meter.add(tokens)
                    runOnUiThread {
                        turn.answer.append(text)
                        turn.view?.write(text)
                        glow?.cancel()
                        metal.heat = maxOf(meter.heat, metal.heat - .05f)
                        if (news != null) { status.accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_NONE; status.text = news }
                    }
                }
                Log.i(TAG, "CHAT %.1f tok/s first=%.2fs n=%d ${engine?.lastDetails}".format(s.tokensPerSec, s.firstTokenSec, s.tokens))
                turn.note = if (s.tokens > 0) "%d tokens per second, started after %.1f s".format(s.tokensPerSec.roundToInt(), s.firstTokenSec) else ""
            } catch (e: Exception) {
                Log.e(TAG, "ask", e)
                turn.failed = true
                turn.note = e.message ?: "The engine stopped and gave no reason. Start a new chat."
            }
            if (stopped) turn.note = "Stopped"
            runOnUiThread {
                turn.view?.finish()
                if (turn.failed && input.text.isEmpty()) input.setText(question) // to change it, or to send it in a new chat
            }
        }
    }

    /** Runs [work] on the worker, after what was given to it before. [text] is there at once, the worker may need a moment. */
    private fun background(text: String, canStop: Boolean = false, work: () -> Unit) {
        warmUp++
        stopped = false
        this.canStop = canStop
        if (jobs++ == 0) show(text)
        showState()
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        worker.execute {
            work()
            runOnUiThread {
                if (--jobs > 0) return@runOnUiThread
                window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                glow(0f, 1400)
                showState()
            }
        }
    }

    /** The metal gets hotter or cools down. */
    private fun glow(to: Float, ms: Long) {
        glow?.cancel()
        glow = ValueAnimator.ofFloat(metal.heat, to).setDuration(ms).apply { addUpdateListener { metal.heat = it.animatedValue as Float }; start() }
    }
    private var glow: ValueAnimator? = null

    // The screen

    /** The screen before the first question. */
    private fun startView() = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        setPadding(dp(SIDE), dp(22), dp(SIDE), dp(14))
        problem?.let { (title, text) ->
            addView(words(28, 34, R.color.head, R.font.headline).apply { this.text = title; isAccessibilityHeading = true })
            addView(words(17, 26, R.color.text).apply { this.text = text; setPadding(0, dp(12), 0, 0); selectable() })
            return@apply
        }
        addView(words(17, 26, R.color.dim).apply {
            text = "Gemma 4 E4B runs inside this phone. The app has no internet access, so nothing you write can leave it." +
                if (google) "\n\nPocketTitan's own engine did not start, so Google's slower one answers. A speed test tries them all again." else ""
        })
        addView(Space(context), LinearLayout.LayoutParams(-1, dp(28), 1f))
        for (example in EXAMPLES) addView(words(28, 34, R.color.text, R.font.headline).apply {
            text = example
            setPadding(0, dp(9), 0, dp(9))
            setTextColor(ColorStateList(arrayOf(intArrayOf(android.R.attr.state_pressed), intArrayOf()),
                intArrayOf(resources.getIntArray(R.array.hot)[5], getColor(R.color.text))))
            setOnClickListener { if (jobs == 0 || !canStop) ask(example, this) }
        })
    }

    private fun showAll() {
        log.removeAllViews()
        if (turns.isEmpty()) log.addView(startView())
        for (turn in turns) log.addView(TurnView(this, turn).apply { restore(running = jobs > 0 && turn === turns.last()) })
        fit()
        showState()
    }

    /** Puts a new question on top of the screen. It moves there from [from]. */
    private fun add(turn: Turn, from: View): Turn {
        val start = IntArray(2).also(from::getLocationInWindow)[1] + from.paddingTop
        if (turns.isEmpty()) log.removeAllViews() else log.getChildAt(log.childCount - 1).minimumHeight = 0
        turns += turn
        val view = TurnView(this, turn)
        log.addView(view)
        view.showResults(running = true)
        touched = false
        follow = false
        fit()
        moving()
        val first = turns.size == 1
        view.addOnLayoutChangeListener(object : View.OnLayoutChangeListener {
            override fun onLayoutChange(v: View, l: Int, t: Int, r: Int, b: Int, ol: Int, ot: Int, or: Int, ob: Int) {
                view.removeOnLayoutChangeListener(this)
                if (!first) { pin(); return }
                scroll.scrollTo(0, 0)
                view.translationY = (start - IntArray(2).also(view::getLocationInWindow)[1] - view.paddingTop).toFloat()
                view.animate().translationY(0f).setDuration(320).setInterpolator(DecelerateInterpolator(2f)).start()
            }
        })
        return turn
    }

    /** The last turn is at least as high as the screen, so that its question can stand at the top. */
    private fun fit() {
        val now = (scroll.height - scroll.paddingTop - scroll.paddingBottom).coerceAtLeast(0)
        log.getChildAt(log.childCount - 1)?.minimumHeight = if (turns.isEmpty()) now + lift else now // the first screen stands still behind the keyboard
        if (room != now && !touched && turns.isNotEmpty()) pin() // the keyboard came or went
        room = now
    }
    private var room = 0

    private fun pin() = scroll.post {
        val top = log.getChildAt(log.childCount - 1).top
        if (ValueAnimator.areAnimatorsEnabled()) scroll.smoothScrollTo(0, top) else scroll.scrollTo(0, top)
    }

    private fun show(text: String) = runOnUiThread { status.accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE; status.text = text }

    private fun showState() {
        val busy = jobs > 0
        val stop = busy && canStop
        status.visibility = if (busy) View.VISIBLE else View.GONE
        action.visibility = if (busy) View.GONE else View.VISIBLE
        action.text = if (problem != null) "Try again" else if (turns.isEmpty()) "Speed test" else "New chat"
        send.text = if (stop) "Stop" else "Send"
        send.isEnabled = stop || problem == null && input.text.isNotBlank()
        input.isEnabled = problem == null
        input.hint = if (turns.isEmpty() && problem == null) "Write a question, or tap one above" else "Write a question"
    }

    private fun act() {
        if (problem != null) {
            prefs.edit().clear().commit() // engines that failed get another chance
            start()
        } else if (turns.isEmpty()) speedTest() else {
            turns.clear()
            showAll()
            scroll.scrollTo(0, 0)
            background("") { engine?.newChat() }
        }
    }

    private fun buildScreen() {
        config = Configuration(resources.configuration)
        log = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        scroll = ScrollView(this).apply {
            clipToPadding = false
            isVerticalScrollBarEnabled = false
            defaultFocusHighlightEnabled = false
            addView(log)
            setOnScrollChangeListener { _, _, _, _, _ -> if (!following) moving(); if (touched) follow = !canScrollVertically(1) }
            addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ -> post { fit() } }
        }
        log.addOnLayoutChangeListener { _, _, top, _, bottom, _, oldTop, _, oldBottom ->
            if (follow && bottom - top != oldBottom - oldTop) { following = true; scroll.scrollTo(0, bottom); following = false }
        }
        shade = View(this).apply {
            val ground = getColor(R.color.ground)
            background = GradientDrawable(GradientDrawable.Orientation.TOP_BOTTOM, intArrayOf(ground, ground, ground and 0xFFFFFF))
        }
        metal = Metal(this)
        input = EditText(this).apply {
            background = null
            typeface = resources.getFont(R.font.text)
            textSize = 18f
            setTextColor(getColor(R.color.on_plate))
            setHintTextColor(getColor(R.color.on_plate_dim))
            highlightColor = 0x40000000
            maxLines = 5
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE or InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
            imeOptions = EditorInfo.IME_FLAG_NO_EXTRACT_UI // or a phone held sideways shows nothing but the text field
            setPadding(dp(SIDE), dp(20), dp(SIDE), dp(8))
            textCursorDrawable = GradientDrawable().apply { setColor(Color.BLACK); setSize(dp(2), 0) }
            listOf(textSelectHandle, textSelectHandleLeft, textSelectHandleRight).forEach { it?.mutate()?.setTint(Color.BLACK) }
            addTextChangedListener(object : TextWatcher {
                override fun beforeTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) = Unit
                override fun onTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) = Unit
                override fun afterTextChanged(s: Editable) { moving(); showState() }
            })
        }
        status = words(16, 22, R.color.on_plate).apply {
            setTypeface(typeface, Typeface.BOLD)
            setPadding(dp(12), 0, 0, 0)
        }
        action = plainButton("", R.color.on_plate) { act() }.apply { textSize = 16f }
        send = plainButton("Send", R.color.on_plate) {
            if (jobs > 0 && canStop) { stopped = true; engine?.stop() } else ask(input.text.toString().trim(), input)
        }.apply {
            textSize = 16f
            setPadding(dp(24), 0, dp(24), 0)
            val states = arrayOf(intArrayOf(android.R.attr.state_enabled), intArrayOf())
            setTextColor(ColorStateList(states, intArrayOf(0xFFE4E3E0.toInt(), getColor(R.color.on_plate_dim))))
            val shape = GradientDrawable().apply { cornerRadius = dp(6).toFloat(); color = ColorStateList(states, intArrayOf(Color.BLACK, 0x1F000000)) }
            background = RippleDrawable(ColorStateList.valueOf(0x40FFFFFF), shape, null)
        }
        plate = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = metal
            isClickable = true // so that nothing under it gets the taps
            addView(input, LinearLayout.LayoutParams(-1, -2))
            addView(LinearLayout(context).apply {
                gravity = Gravity.CENTER_VERTICAL
                setPadding(dp(SIDE) - dp(12), 0, dp(SIDE), 0)
                addView(FrameLayout(context).apply { // only one of them is there at a time
                    addView(status, FrameLayout.LayoutParams(-2, -2, Gravity.CENTER_VERTICAL))
                    addView(action, FrameLayout.LayoutParams(-2, -2))
                }, LinearLayout.LayoutParams(0, -2, 1f))
                addView(send, LinearLayout.LayoutParams(-2, dp(48)))
            })
            addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ -> post { place() } } // not now, while the layout is being made
        }
        root = FrameLayout(this).apply {
            setBackgroundColor(getColor(R.color.ground))
            addView(scroll)
            addView(shade, FrameLayout.LayoutParams(-1, 0))
            addView(plate, FrameLayout.LayoutParams(-1, -2, Gravity.BOTTOM))
            setOnApplyWindowInsetsListener { _, insets ->
                bars = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
                lift = maxOf(0, insets.getInsets(WindowInsets.Type.ime()).bottom - bars.bottom)
                place()
                WindowInsets.CONSUMED
            }
            setWindowInsetsAnimationCallback(object : WindowInsetsAnimation.Callback(DISPATCH_MODE_STOP) { // the plate rides on the keyboard
                private var way = 0
                private var shift = 0 // of the text, whose end stays in sight if it was
                private var end = false
                private fun move(part: Float) { plate.translationY = way * (1 - part); log.translationY = shift * (1 - part) }
                override fun onPrepare(animation: WindowInsetsAnimation) {
                    way = lift
                    shift = scroll.scrollY
                    end = turns.isNotEmpty() && touched && !scroll.canScrollVertically(1)
                    moving()
                }
                override fun onStart(animation: WindowInsetsAnimation, bounds: WindowInsetsAnimation.Bounds): WindowInsetsAnimation.Bounds {
                    way = lift - way
                    if (end && way > 0) {
                        val last = log.getChildAt(log.childCount - 1) as ViewGroup
                        val hidden = last.top + last.getChildAt(last.childCount - 1).bottom + last.paddingBottom - scroll.scrollY - (scroll.height - scroll.paddingTop - scroll.paddingBottom)
                        if (hidden > 0) scroll.scrollBy(0, hidden)
                    }
                    shift = scroll.scrollY - shift
                    move(0f)
                    return bounds
                }
                override fun onProgress(insets: WindowInsets, running: List<WindowInsetsAnimation>): WindowInsets {
                    running.firstOrNull { it.typeMask and WindowInsets.Type.ime() != 0 }?.let { move(it.interpolatedFraction) }
                    return insets
                }
                override fun onEnd(animation: WindowInsetsAnimation) = move(1f)
            })
        }
        actionBar?.hide()
        setContentView(root)
        val light = if (resources.configuration.isNightModeActive) 0 else APPEARANCE_LIGHT_STATUS_BARS
        window.insetsController?.setSystemBarsAppearance(light or APPEARANCE_LIGHT_NAVIGATION_BARS, APPEARANCE_LIGHT_STATUS_BARS or APPEARANCE_LIGHT_NAVIGATION_BARS)
    }

    private var bars = Insets.NONE
    private var lift = 0 // of the plate, for the keyboard

    /** Puts everything where the bars of the phone and the keyboard leave room. */
    private fun place() {
        val side = maxOf(bars.left, bars.right, (root.width - dp(680)) / 2)
        plate.setPadding(side, 0, side, bars.bottom + dp(10)) // also over a keyboard, which hides the lowest part: so it moves without a jump
        (plate.layoutParams as FrameLayout.LayoutParams).let { if (it.bottomMargin != lift) { it.bottomMargin = lift; plate.requestLayout() } }
        shade.layoutParams.let { val h = bars.top + dp(14); if (it.height != h) { it.height = h; shade.requestLayout() } }
        scroll.setPadding(side, bars.top, side, plate.height + lift)
    }

    override fun onConfigurationChanged(new: Configuration) {
        super.onConfigurationChanged(new)
        if (new.diff(config) and (ActivityInfo.CONFIG_UI_MODE or ActivityInfo.CONFIG_FONT_SCALE or ActivityInfo.CONFIG_DENSITY) == 0) return
        val text = input.text
        val said = status.text
        val place = scroll.scrollY
        buildScreen()
        input.setText(text)
        input.setSelection(text.length)
        status.text = said
        showAll()
        scroll.post { scroll.scrollTo(0, place) }
    }

    /** While something moves, and for a second after that, the engine leaves the phone room to draw. */
    private fun moving() {
        engine?.drawing(true)
        root.removeCallbacks(still)
        root.postDelayed(still, 1000)
    }
    private val still = Runnable { engine?.drawing(false) }

    override fun dispatchTouchEvent(e: MotionEvent): Boolean {
        moving()
        if (e.action == MotionEvent.ACTION_MOVE) touched = true
        return super.dispatchTouchEvent(e)
    }

    private companion object {
        const val TAG = "PocketTitan"
        const val TRYING = "trying"
        val EXAMPLES = listOf(
            "Why does titanium change color when it gets hot?",
            "Write a Python function that checks a password",
            "Compare TCP and UDP in a table",
            "Plan three dinners with eggs and rice",
        )
        val TEST_PROMPTS = listOf(
            "Write a Python function that checks whether a string is a palindrome.",
            "Rewrite this politely: Send me the report now, you are late again and the whole team is waiting for you.",
            "Explain why the sky is blue.",
        )
    }
}
