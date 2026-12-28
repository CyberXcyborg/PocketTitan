package app.pockettitan

import android.animation.ValueAnimator
import android.app.Activity
import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.pm.ActivityInfo
import android.content.res.ColorStateList
import android.content.res.Configuration
import android.graphics.Insets
import android.graphics.drawable.ColorDrawable
import android.graphics.drawable.LayerDrawable
import android.os.Bundle
import android.text.Editable
import android.text.InputType
import android.text.Spannable
import android.text.Spanned
import android.text.TextWatcher
import android.text.style.AbsoluteSizeSpan
import android.text.style.LineHeightSpan
import android.text.style.TypefaceSpan
import android.util.Log
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.view.ViewTreeObserver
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
import android.widget.ImageButton
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Space
import android.widget.TextView
import java.io.File
import java.util.concurrent.Executors
import kotlin.math.roundToInt

open class MainActivity : Activity() {
    private val worker = Executors.newSingleThreadExecutor()
    @Volatile private var engine: ChatEngine? = null
    private val prefs by lazy { getSharedPreferences("speed", MODE_PRIVATE) }
    private val model by lazy { File(getExternalFilesDir(null), "model.litertlm") }

    private lateinit var root: FrameLayout
    private lateinit var scroll: ScrollView
    private lateinit var log: LinearLayout
    private lateinit var strip: LinearLayout // at the top
    private lateinit var cloth: LinearLayout // at the bottom
    private lateinit var field: LinearLayout // to write in
    private lateinit var again: Button // instead of it when something is wrong
    private lateinit var input: EditText
    private lateinit var status: TextView
    private lateinit var action: Button
    private lateinit var send: ImageButton

    /** Everything on the screen can be built again from these, which happens after a change of theme or text size. */
    private val turns = ArrayList<Turn>()
    @Volatile private var problem: Pair<String, String>? = null // what is wrong, and what to do
    private var fallback: String? = null // why one of Google's engines answers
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
            "1. Copy the Gemma 4 E4B file to this folder on the phone:\n`${model.parent}`\n2. Name it `${model.name}`\n3. Tap Try again."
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
            return create(mode).also { engine = it }
        } finally {
            prefs.edit().remove(TRYING).commit()
        }
    }

    protected open fun create(mode: Mode): ChatEngine = when (mode) {
        Mode.TITAN -> TitanEngine(model, assets.open("e4b.recipe").use { it.readBytes() }, File(cacheDir, "shaders"))
        else -> TurboEngine(model.path, cacheDir.path, mode)
    }

    private fun load() {
        show("Loading the model")
        val start = System.nanoTime()
        val measured = Mode.entries.filter { prefs.contains(it.name) }.associateWith { prefs.getFloat(it.name, 0f) }
        var error: Throwable? = null // of our own engine, or else the first one
        for (mode in loadOrder(measured)) {
            try {
                open(mode).newChat()
                // After a speed test Google's engines leave 2.1 GB here, which only they can use
                if (mode == Mode.TITAN) cacheDir.listFiles()?.filter { it.name.startsWith(model.name + "_") }?.forEach { it.delete() }
                Log.i(TAG, "READY ${mode.name} after %.1f s".format((System.nanoTime() - start) / 1e9))
                val why = if (mode == Mode.TITAN) null else "PocketTitan’s own engine did not start, so Google’s slower one answers. " +
                    (sentence(error?.message)?.let { "The reason: $it " } ?: "") + "A speed test tries them all again."
                runOnUiThread { if (fallback != why) { fallback = why; if (turns.isEmpty()) showAll() } }
                return
            } catch (e: Exception) {
                Log.e(TAG, "load ${mode.name}", e)
                if (error == null || mode == Mode.TITAN) error = e
            }
        }
        problem = "The model did not load" to (sentence(error?.message) ?: "Every engine failed its last speed test.") +
            "\n\nCheck that the model file is complete, or copy it again. Then tap Try again. If that does not help, restart the phone."
        runOnUiThread { showAll(); pin() }
    }

    private fun speedTest() {
        val turn = add(Turn("Speed test", results = LinkedHashMap()), action)
        background("Testing 1 of ${Mode.entries.size}", canStop = true) {
            fun ask(e: ChatEngine, prompt: String, tokens: Int, answer: StringBuilder = StringBuilder()): Speed {
                check(!stopped) { "Stopped" }
                e.newChat(greedy = true, maxTokens = tokens)
                return e.ask(prompt) { text, _ -> answer.append(text) }
            }
            for (mode in Mode.entries) {
                if (stopped) break
                show("Testing ${mode.ordinal + 1} of ${Mode.entries.size}")
                val answers = TEST_PROMPTS.map { StringBuilder() }
                val speed = try {
                    val e = open(mode)
                    prefs.edit().putString(TRYING, mode.name).commit()
                    ask(e, "Say hello.", 16) // warm-up, not counted
                    total(TEST_PROMPTS.zip(answers) { prompt, answer ->
                        ask(e, prompt, 128, answer).also {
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
                val result = Result(speed, oneSecond(answers.reversed().joinToString(" ") { plain(it) }, speed)) // the question about the sky first
                runOnUiThread { turn.results!![mode] = result; turn.view?.showResults() }
            }
            runOnUiThread {
                if (stopped) { turn.done = true; turn.view?.showResults() }
                canStop = false // only the test can be stopped, not what comes now
                showState()
            }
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
            if (problem != null) return@background runOnUiThread { // it was sent while the model was loading
                turns -= turn
                giveBack(question)
                showAll()
                pin()
            }
            if (!stopped) try {
                show("Reading your question")
                val meter = Meter()
                val s = (engine ?: error("")).ask(question) { text, tokens ->
                    val news = meter.add(tokens)
                    runOnUiThread {
                        turn.answer.append(text)
                        turn.view?.write(text)
                        if (news == null || stopped) return@runOnUiThread
                        status.accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_NONE
                        status.text = news
                    }
                }
                Log.i(TAG, "CHAT %.1f tok/s first=%.2fs n=%d ${engine?.lastDetails}".format(s.tokensPerSec, s.firstTokenSec, s.tokens))
                turn.note = if (s.tokens > 0) "%d tokens per second, started after %.1f s".format(s.tokensPerSec.roundToInt(), s.firstTokenSec) else ""
            } catch (e: Exception) {
                Log.e(TAG, "ask", e)
                turn.failed = !stopped // Google's engine ends with an error when it is told to stop
                turn.note = advice(e.message)
            }
            if (stopped) turn.note = "Stopped"
            runOnUiThread {
                turn.done = true
                turn.view?.finish()
                if (turn.failed) { giveBack(question); if (!touched) pin() }
            }
        }
    }

    /** Puts a question that has no answer back into the text field, before what was written there since. */
    private fun giveBack(question: String) = input.text.insert(0, if (input.text.isEmpty()) question else "$question\n")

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
                showState()
            }
        }
    }

    // The screen

    /** The screen before the first question, or what is wrong. */
    private fun startView() = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        setPadding(0, dp(14), 0, dp(10))
        val wrong = problem
        if (wrong == null) addView(Space(context), LinearLayout.LayoutParams(-1, dp(8), 1f))
        addView(words(24, 31, R.color.ink, 680).apply {
            text = wrong?.first ?: "What do you want to know?"
            isAccessibilityHeading = true
            setPadding(dp(SIDE), 0, dp(SIDE), 0)
        })
        addView(AnswerView(context).apply {
            finish(wrong?.second ?: ("Gemma 4 E4B answers on this phone. The app has no internet access." +
                (fallback?.let { "\n\n$it" } ?: "")))
            val text = (getChildAt(0) as? TextView)?.text as? Spannable
            val path = text?.indexOf(model.parent!!) ?: -1
            val lines = LineHeightSpan.Standard(sp(21f).roundToInt())
            val apart = LineHeightSpan { t, start, end, top, height, m ->
                lines.chooseHeight(t, start, end, top, height, m)
                if (start == path) { m.ascent -= dp(6); m.top -= dp(6) } // or it seems to belong to the sentence above it
            }
            if (path >= 0) for (span in listOf(TypefaceSpan(mono()), AbsoluteSizeSpan(sp(14f).roundToInt()), apart))
                text!!.setSpan(span, path, path + model.parent!!.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(16) })
        if (wrong != null) return@apply
        addView(Space(context), LinearLayout.LayoutParams(-1, dp(8), 1f))
        for (example in EXAMPLES) addView(words(16, 22, R.color.ink).apply {
            text = example
            gravity = Gravity.CENTER_VERTICAL
            minHeight = dp(48)
            setPadding(dp(16), dp(12), dp(16), dp(12))
            background = pressable(area(R.color.page, 16, line = true))
            setOnClickListener { if (jobs == 0 || !canStop) ask(example, this) }
        }, LinearLayout.LayoutParams(-1, -2).apply { setMargins(dp(SIDE), dp(8), dp(SIDE), 0) })
    }

    private fun showAll() {
        log.removeAllViews()
        for (turn in turns) log.addView(TurnView(this, turn).apply { restore() })
        if (turns.isEmpty() || problem != null) log.addView(startView())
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
        view.showResults()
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
        val now = space()
        log.getChildAt(log.childCount - 1)?.minimumHeight = if (turns.isEmpty()) now + lift else now // the first screen stands still behind the keyboard
        if (room != now && !touched && turns.isNotEmpty()) pin() // the keyboard came or went
        room = now
    }
    private var room = 0
    private fun space() = (scroll.height - scroll.paddingTop - scroll.paddingBottom).coerceAtLeast(0)

    /** Shows the last question at the top. After an error its end is more important. */
    private fun pin() = scroll.post {
        val last = log.getChildAt(log.childCount - 1).top
        val top = if (problem == null && turns.lastOrNull()?.failed == true) maxOf(last, end() - space()) else last
        if (ValueAnimator.areAnimatorsEnabled()) scroll.smoothScrollTo(0, top) else scroll.scrollTo(0, top)
    }

    /** Where the last turn ends, without the free space under it. */
    private fun end(): Int {
        val last = log.getChildAt(log.childCount - 1) as ViewGroup
        return last.top + last.getChildAt(last.childCount - 1).bottom + last.paddingBottom
    }

    private fun show(text: String) = runOnUiThread { status.accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE; status.text = text }

    private fun showState() {
        val busy = jobs > 0
        val wrong = problem != null // then there is nothing to write, only to try again
        val stop = busy && canStop
        status.visibility = if (busy && !wrong) View.VISIBLE else View.GONE
        action.visibility = if (busy || wrong) View.INVISIBLE else View.VISIBLE
        action.text = if (turns.isEmpty()) "Speed test" else "New chat"
        field.visibility = if (wrong) View.GONE else View.VISIBLE
        again.visibility = if (wrong) View.VISIBLE else View.GONE
        send.setImageResource(if (stop) R.drawable.stop else R.drawable.send)
        send.contentDescription = if (stop) "Stop" else "Send"
        send.isEnabled = if (stop) !stopped else input.text.isNotBlank()
        send.alpha = if (send.isEnabled) 1f else .4f
    }

    private fun act() {
        if (turns.isEmpty()) speedTest() else {
            turns.clear()
            showAll()
            scroll.scrollTo(0, 0)
            background("") {
                try { engine?.newChat() } catch (e: Exception) { Log.e(TAG, "new chat", e); load() }
            }
        }
    }

    private fun send() {
        if (problem != null) {
            prefs.edit().clear().commit() // engines that failed get another chance
            start()
        } else if (jobs > 0 && canStop) {
            stopped = true
            engine?.stop()
            show("Stopping") // an engine that is just loading does not stop before it is done
            showState()
        } else ask(input.text.toString().trim(), input)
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
        action = plainButton("", 16) { act() }
        strip = LinearLayout(this).apply {
            gravity = Gravity.CENTER_VERTICAL
            setOnTouchListener { _, _ -> true } // so that nothing under it gets the taps
            background = LayerDrawable(arrayOf(ColorDrawable(getColor(R.color.line)), ColorDrawable(getColor(R.color.page)))).apply { setLayerInsetBottom(1, dp(1)) }
            addView(words(18, 24, R.color.ink, 680).apply { text = "PocketTitan" }, LinearLayout.LayoutParams(0, -2, 1f))
            addView(action)
        }
        input = EditText(this).apply {
            background = null
            typeface = face()
            textSize = 17f
            lineHeight = (textSize * 24 / 17).roundToInt()
            steady()
            hint = "Write a question"
            setTextColor(getColor(R.color.ink))
            setHintTextColor(getColor(R.color.dim))
            setPadding(dp(18), dp(12), dp(8), dp(12))
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE or InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
            imeOptions = EditorInfo.IME_FLAG_NO_EXTRACT_UI // or a phone held sideways shows nothing but the text field
            addTextChangedListener(object : TextWatcher {
                override fun beforeTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) = Unit
                override fun onTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) = Unit
                override fun afterTextChanged(s: Editable) { moving(); showState() }
            })
        }
        status = words(14, 20, R.color.dim).apply { setPadding(dp(SIDE), dp(8), dp(SIDE), 0) }
        send = ImageButton(this).apply {
            background = pressable(area(R.color.accent, 20))
            imageTintList = ColorStateList.valueOf(getColor(R.color.on_accent))
            setOnClickListener { send() }
        }
        field = LinearLayout(this).apply {
            gravity = Gravity.BOTTOM
            background = area(R.color.slab, 24)
            addView(input, LinearLayout.LayoutParams(0, -2, 1f))
            addView(send, LinearLayout.LayoutParams(dp(40), dp(40)).apply { setMargins(0, dp(4), dp(4), dp(4)) })
        }
        again = plainButton("Try again", 17) { send() }.apply {
            setTextColor(getColor(R.color.on_accent))
            background = pressable(area(R.color.accent, 24))
        }
        cloth = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(getColor(R.color.page))
            setOnTouchListener { _, _ -> true }
            addView(status)
            for (v in listOf(field, again)) addView(v, LinearLayout.LayoutParams(-1, -2).apply { setMargins(dp(12), dp(8), dp(12), 0) })
            addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ -> post { place() } } // not now, while the layout is being made
        }
        root = FrameLayout(this).apply {
            setBackgroundColor(getColor(R.color.page))
            addView(scroll)
            addView(strip, FrameLayout.LayoutParams(-1, 0))
            addView(cloth, FrameLayout.LayoutParams(-1, -2, Gravity.BOTTOM))
            setOnApplyWindowInsetsListener { _, insets ->
                bars = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
                lift = maxOf(0, insets.getInsets(WindowInsets.Type.ime()).bottom - bars.bottom)
                place()
                WindowInsets.CONSUMED
            }
            setWindowInsetsAnimationCallback(object : WindowInsetsAnimation.Callback(DISPATCH_MODE_STOP) { // the cloth rides on the keyboard
                private var way = 0
                private var shift = 0 // of the text, whose end stays in sight if it was
                private var end = false
                private fun move(part: Float) { cloth.translationY = way * (1 - part); log.translationY = shift * (1 - part) }
                override fun onPrepare(animation: WindowInsetsAnimation) {
                    way = lift
                    shift = scroll.scrollY
                    end = turns.isNotEmpty() && touched && !scroll.canScrollVertically(1)
                    moving()
                }
                override fun onStart(animation: WindowInsetsAnimation, bounds: WindowInsetsAnimation.Bounds): WindowInsetsAnimation.Bounds {
                    way = lift - way
                    if (end && way > 0) {
                        val hidden = end() - scroll.scrollY - space()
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
        var waits = 0
        root.viewTreeObserver.addOnPreDrawListener(object : ViewTreeObserver.OnPreDrawListener {
            /** The first picture waits until everything has its place, which takes three layouts. */
            override fun onPreDraw(): Boolean {
                val placed = scroll.paddingBottom == cloth.height + lift && room == space() && !root.isLayoutRequested
                if (!placed && waits++ < 20) { root.postInvalidateOnAnimation(); return false }
                root.viewTreeObserver.removeOnPreDrawListener(this)
                return true
            }
        })
        val light = if (resources.configuration.isNightModeActive) 0 else APPEARANCE_LIGHT_STATUS_BARS or APPEARANCE_LIGHT_NAVIGATION_BARS
        window.insetsController?.setSystemBarsAppearance(light, APPEARANCE_LIGHT_STATUS_BARS or APPEARANCE_LIGHT_NAVIGATION_BARS)
    }

    private var bars = Insets.NONE
    private var lift = 0 // of the cloth, for the keyboard

    /** Puts everything where the bars of the phone and the keyboard leave room. */
    private fun place() {
        val side = maxOf(bars.left, bars.right, (root.width - dp(680)) / 2)
        cloth.setPadding(side, 0, side, bars.bottom + dp(8)) // also over a keyboard, which hides the lowest part: so it moves without a jump
        (cloth.layoutParams as FrameLayout.LayoutParams).let { if (it.bottomMargin != lift) { it.bottomMargin = lift; cloth.requestLayout() } }
        val bare = low && lift > 0 // no room for a title beside the keyboard
        val top = bars.top + if (bare) 0 else dp(56)
        for (i in 0 until strip.childCount) strip.getChildAt(i).alpha = if (bare) 0f else 1f
        val used = top + lift + cloth.paddingBottom + (if (status.visibility == View.VISIBLE) status.height else 0) + dp(8) + input.paddingTop + input.paddingBottom
        val lines = ((root.height - used) / input.lineHeight).coerceIn(1, 5) // or the button leaves the screen
        if (input.maxLines != lines) input.maxLines = lines
        strip.setPadding(side + dp(SIDE), bars.top, side + dp(SIDE - 12), 0)
        strip.layoutParams.let { if (it.height != top) { it.height = top; strip.requestLayout() } }
        scroll.setPadding(side, top, side, cloth.height + lift)
    }

    override fun onConfigurationChanged(new: Configuration) {
        super.onConfigurationChanged(new)
        if (new.diff(config) and (ActivityInfo.CONFIG_UI_MODE or ActivityInfo.CONFIG_FONT_SCALE or ActivityInfo.CONFIG_DENSITY or
                ActivityInfo.CONFIG_FONT_WEIGHT_ADJUSTMENT) == 0) {
            return
        }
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
            "Compare TCP and UDP in a short table",
            "Plan three dinners with eggs and rice",
        )
        val TEST_PROMPTS = listOf(
            "Write a Python function that checks whether a string is a palindrome.",
            "Rewrite this politely: Send me the report now, you are late again and the whole team is waiting for you.",
            "Explain why the sky is blue.",
        )
    }
}
