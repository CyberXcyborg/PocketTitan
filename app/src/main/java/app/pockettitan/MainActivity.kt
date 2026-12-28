package app.pockettitan

import android.animation.ValueAnimator
import android.app.Activity
import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.pm.ActivityInfo
import android.content.res.ColorStateList
import android.content.res.Configuration
import android.graphics.Insets
import android.graphics.drawable.GradientDrawable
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
import android.view.animation.LinearInterpolator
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
import kotlin.math.abs
import kotlin.math.roundToInt

open class MainActivity : Activity() {
    private val worker = Executors.newSingleThreadExecutor()
    @Volatile private var engine: ChatEngine? = null
    private val prefs by lazy { getSharedPreferences("speed", MODE_PRIVATE) }
    private val model by lazy { File(getExternalFilesDir(null), "model.litertlm") }

    private lateinit var root: FrameLayout
    private lateinit var scroll: ScrollView
    private lateinit var log: LinearLayout
    private lateinit var strip: View // behind the bar at the top of the phone
    private lateinit var edge: View // behind the buttons of the phone, if they are at the side
    private lateinit var cloth: LinearLayout // to write on
    private lateinit var row: LinearLayout // the lower part of it
    private lateinit var input: EditText
    private lateinit var status: Status
    private lateinit var action: Button
    private lateinit var between: View // the free space after it
    private lateinit var send: Button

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
                var shown = 0.0 // the speed that the letters have the width of
                val s = (engine ?: error("")).ask(question) { text, tokens ->
                    val news = meter.add(tokens)
                    val speed = meter.speed
                    runOnUiThread {
                        turn.answer.append(text)
                        turn.view?.write(text)
                        if (news == null || stopped) return@runOnUiThread
                        status.accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_NONE
                        status.text = news
                        if (abs(speed - shown) >= 4) { shown = speed; status.wide = liveWidth(speed) } // not with every small change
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
        addView(Fitted(context, wrong?.first ?: "Nothing you write can leave this phone", first = wrong == null))
        addView(AnswerView(context).apply {
            finish(wrong?.second ?: ("Gemma 4 E4B answers here, inside the phone. The app has no internet access." +
                (fallback?.let { "\n\n$it" } ?: "")))
            val text = (getChildAt(0) as? TextView)?.text as? Spannable
            val path = text?.indexOf(model.parent!!) ?: -1
            val lines = LineHeightSpan.Standard(sp(21f).roundToInt())
            val apart = LineHeightSpan { t, start, end, top, height, m ->
                lines.chooseHeight(t, start, end, top, height, m)
                if (start == path) { m.ascent -= dp(6); m.top -= dp(6) } // or it seems to belong to the sentence above it
            }
            if (path >= 0) for (span in listOf(TypefaceSpan(mono(75)), AbsoluteSizeSpan(sp(14f).roundToInt()), apart))
                text!!.setSpan(span, path, path + model.parent!!.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        }, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(16) })
        if (wrong != null) return@apply
        addView(Space(context), LinearLayout.LayoutParams(-1, dp(8), 1f))
        addView(Examples())
    }

    /** Questions to tap. All have the same size, and each has letters so wide that it fills its line, if all of them can do that. */
    private inner class Examples : LinearLayout(this@MainActivity) {
        private var room = 0

        init {
            orientation = VERTICAL
            for (example in EXAMPLES) addView(words(18, 24, R.color.ink, 75, 600).apply {
                text = example
                gravity = Gravity.CENTER_VERTICAL
                minHeight = dp(48)
                setPadding(dp(SIDE), dp(10), dp(SIDE), dp(10))
                background = touch(SIDE)
                setOnClickListener { if (jobs == 0 || !canStop) ask(example, this) }
            })
        }

        override fun onMeasure(w: Int, h: Int) {
            val now = MeasureSpec.getSize(w) - 2 * dp(SIDE) - dp(1)
            if (now != room) { room = now; fit() }
            super.onMeasure(w, h)
        }

        private fun fit() {
            val size = generateSequence(18f) { it - .25f }.takeWhile { it >= 16 }.find { size -> EXAMPLES.all { measure(it, 50, 600, 18) * sp(size) <= room } }
            val fill = EXAMPLES.all { measure(it, 150, 600, 18) * sp(18f) >= room }
            for (i in EXAMPLES.indices) (getChildAt(i) as TextView).run {
                textSize = size ?: 18f
                fun wide(width: Int) = measure(EXAMPLES[i], width, 600, 18) * textSize
                typeface = face(if (size == null) 75 else if (!fill) 90 else stretch(wide(50), wide(100), wide(150), room.toFloat()).toInt(), 600, 18)
            }
        }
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

    private fun show(text: String) = runOnUiThread { status.accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE; status.text = text; status.wide = 50 }

    private fun showState() {
        val busy = jobs > 0
        val wrong = problem != null // then there is nothing to write, only to try again
        val word = if (wrong) "Try again" else if (busy && canStop) "Stop" else "Send"
        val ready = if (word == "Stop") !stopped else wrong || input.text.isNotBlank()
        status.visibility = if (busy && !wrong) View.VISIBLE else View.GONE
        action.visibility = if (busy || wrong) View.GONE else View.VISIBLE
        between.visibility = if (busy && !wrong) View.GONE else View.VISIBLE
        action.text = if (turns.isEmpty()) "Speed test" else "New chat"
        input.visibility = if (wrong) View.GONE else View.VISIBLE
        input.hint = if (turns.isEmpty() && !low) "Write a question, or tap one above" else if (word == "Stop") "Write the next question" else "Write a question"
        input.requestLayout() // or it stays as high as the hint before
        row.setPadding(row.paddingLeft, if (wrong && !low) dp(20) else 0, row.paddingRight, 0)
        shape(if (ready || word == "Stop") SHAPES.lastIndex else 0, slowly = word == "Send" && send.text == "Send")
        send.text = word
        send.isEnabled = ready
    }

    /** "Send" gets wide and heavy when there is something to send. */
    private fun shape(to: Int, slowly: Boolean) {
        if (to == goal && slowly) return
        goal = to
        growing?.cancel()
        fun set(n: Int) { shape = n; send.typeface = SHAPES[n].let { (width, weight) -> face(width, weight, 24) } }
        if (!slowly) return set(to)
        growing = ValueAnimator.ofInt(shape, to).setDuration(120).apply {
            interpolator = LinearInterpolator()
            addUpdateListener { if (it.animatedValue != shape) set(it.animatedValue as Int) }
            start()
        }
    }
    private var shape = 0
    private var goal = 0
    private var growing: ValueAnimator? = null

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
        strip = View(this).apply { setBackgroundColor(getColor(R.color.page)) }
        input = EditText(this).apply {
            background = null
            typeface = face(size = 18)
            textSize = 18f
            lineHeight = (textSize * 26 / 18).roundToInt()
            steady()
            setTextColor(getColor(R.color.on_cloth))
            setHintTextColor(getColor(R.color.on_cloth_dim))
            highlightColor = 0x40FFFFFF
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE or InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
            imeOptions = EditorInfo.IME_FLAG_NO_EXTRACT_UI // or a phone held sideways shows nothing but the text field
            textCursorDrawable = GradientDrawable().apply { setColor(getColor(R.color.on_cloth)); setSize(dp(2), 0) }
            listOf(textSelectHandle, textSelectHandleLeft, textSelectHandleRight).forEach { it?.mutate()?.setTint(getColor(R.color.on_cloth)) }
            addTextChangedListener(object : TextWatcher {
                override fun beforeTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) = Unit
                override fun onTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) = Unit
                override fun afterTextChanged(s: Editable) { moving(); showState() }
            })
        }
        status = Status(this).apply {
            setPadding(dp(12), 0, 0, 0)
            gravity = Gravity.CENTER_VERTICAL
            minHeight = dp(48)
        }
        between = Space(this)
        action = plainButton("", 17, cloth = true) { act() }
        send = plainButton("", 24, cloth = true) { send() }.apply {
            setTextColor(ColorStateList(arrayOf(intArrayOf(android.R.attr.state_enabled), intArrayOf()),
                intArrayOf(getColor(R.color.on_cloth), getColor(R.color.on_cloth_dim))))
        }
        row = LinearLayout(this).apply {
            gravity = Gravity.TOP // then all words stand on one line
            minimumHeight = dp(52) // the smaller words go down for that
            setPadding(dp(SIDE) - dp(12), 0, dp(SIDE) - dp(12), 0)
            addView(action, LinearLayout.LayoutParams(-2, -2))
            addView(between, LinearLayout.LayoutParams(0, 0, 1f))
            addView(status, LinearLayout.LayoutParams(0, -2, 1f)) // never together with the two before it
            addView(send, LinearLayout.LayoutParams(-2, -2))
        }
        cloth = LinearLayout(this).apply {
            gravity = Gravity.BOTTOM
            setBackgroundColor(getColor(R.color.cloth))
            setOnTouchListener { _, _ -> true } // so that nothing under it gets the taps
            addView(input)
            addView(row)
            addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ -> post { place() } } // not now, while the layout is being made
        }
        arrange()
        edge = View(this).apply { setBackgroundColor(getColor(R.color.cloth)) }
        root = FrameLayout(this).apply {
            setBackgroundColor(getColor(R.color.page))
            addView(scroll)
            addView(strip, FrameLayout.LayoutParams(-1, 0))
            addView(edge, FrameLayout.LayoutParams(0, -1))
            addView(cloth, FrameLayout.LayoutParams(-1, -2, Gravity.BOTTOM))
            setOnApplyWindowInsetsListener { _, insets ->
                bars = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
                val buttons = insets.getInsets(WindowInsets.Type.navigationBars())
                edge.layoutParams = FrameLayout.LayoutParams(buttons.left + buttons.right, -1, if (buttons.left > 0) Gravity.LEFT else Gravity.RIGHT)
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
        val light = if (resources.configuration.isNightModeActive) 0 else APPEARANCE_LIGHT_STATUS_BARS
        window.insetsController?.setSystemBarsAppearance(light, APPEARANCE_LIGHT_STATUS_BARS or APPEARANCE_LIGHT_NAVIGATION_BARS)
    }

    /** The row with the buttons is under the text field, or beside it if the phone lies on its side. */
    private fun arrange() {
        cloth.orientation = if (low) LinearLayout.HORIZONTAL else LinearLayout.VERTICAL
        for (v in listOf(input, row)) v.layoutParams = if (low) LinearLayout.LayoutParams(0, -2, 1f) else LinearLayout.LayoutParams(-1, -2)
        input.setPadding(dp(SIDE), dp(if (low) 12 else 20), if (low) 0 else dp(SIDE), dp(8))
    }

    private var bars = Insets.NONE
    private var lift = 0 // of the cloth, for the keyboard

    /** Puts everything where the bars of the phone and the keyboard leave room. */
    private fun place() {
        val side = maxOf(bars.left, bars.right, (root.width - dp(680)) / 2)
        cloth.setPadding(side, 0, side, bars.bottom + dp(6)) // also over a keyboard, which hides the lowest part: so it moves without a jump
        (cloth.layoutParams as FrameLayout.LayoutParams).let { if (it.bottomMargin != lift) { it.bottomMargin = lift; cloth.requestLayout() } }
        if (low) { // its last line stands on the same line as the buttons
            val under = row.height - send.top - send.baseline - input.paint.fontMetricsInt.bottom
            if (input.paddingBottom != under) input.setPadding(input.paddingLeft, input.paddingTop, input.paddingRight, under)
        }
        val room = root.height - bars.top - lift - cloth.paddingBottom - input.paddingTop - input.paddingBottom - if (low) 0 else row.height
        val lines = (room / input.lineHeight).coerceIn(1, 5) // or the buttons leave the screen
        if (input.maxLines != lines) input.maxLines = lines
        strip.layoutParams.let { if (it.height != bars.top) { it.height = bars.top; strip.requestLayout() } }
        scroll.setPadding(side, bars.top, side, cloth.height + lift)
    }

    override fun onConfigurationChanged(new: Configuration) {
        super.onConfigurationChanged(new)
        if (new.diff(config) and (ActivityInfo.CONFIG_UI_MODE or ActivityInfo.CONFIG_FONT_SCALE or ActivityInfo.CONFIG_DENSITY or
                ActivityInfo.CONFIG_FONT_WEIGHT_ADJUSTMENT) == 0) {
            arrange()
            if (turns.isEmpty()) showAll() // its big letters depend on the height
            return
        }
        val text = input.text
        val said = status.text
        val wide = status.wide
        val place = scroll.scrollY
        buildScreen()
        input.setText(text)
        input.setSelection(text.length)
        status.text = said
        status.wide = wide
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
        val SHAPES = listOf(75 to 500, 90 to 600, 110 to 700, 125 to 800) // of the word Send: width and weight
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
