package app.pockettitan

import android.annotation.SuppressLint
import android.content.Context
import android.text.TextUtils
import android.view.Gravity
import android.widget.LinearLayout
import android.widget.TextView

/** One question with its answer, or a speed test with its results. */
class Turn(val title: String, val results: MutableMap<Mode, Result>? = null) {
    val answer = StringBuilder()
    var note = ""
    var done = false
    var failed = false // then the note says why, and what to do
    var view: TurnView? = null
}

/** The question in big letters, the answer under it, and a note at the end. */
@SuppressLint("ViewConstructor")
class TurnView(context: Context, private val turn: Turn) : LinearLayout(context) {
    private val answer = AnswerView(context)
    private val note = context.words(14, 20, R.color.dim).apply { accessibilityLiveRegion = ACCESSIBILITY_LIVE_REGION_POLITE }
    private val copy = context.copyButton { plain(turn.answer) }
    private val foot = LinearLayout(context).apply {
        gravity = Gravity.CENTER_VERTICAL
        setPadding(dp(SIDE), dp(10), dp(SIDE) - dp(12), 0)
        minimumHeight = dp(58)
        addView(note, LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f))
        addView(copy)
        visibility = INVISIBLE
    }

    init {
        orientation = VERTICAL
        setPadding(0, dp(14), 0, dp(26))
        addView(title(turn.title))
        addView(answer, below(16))
        addView(foot)
        turn.view = this
    }

    private fun below(space: Int) = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply { topMargin = dp(space) }

    /** Adds what the engine just wrote. */
    fun write(text: String) = answer.write(text)

    /** Shows the note after the last word. */
    fun finish() {
        if (turn.results == null) answer.finish()
        copy.visibility = if (turn.answer.isEmpty()) GONE else VISIBLE
        foot.visibility = VISIBLE
        if (!turn.failed) { note.text = turn.note; return } // after it is visible, or TalkBack does not read it out
        val error = AnswerView(context).apply { accessibilityLiveRegion = ACCESSIBILITY_LIVE_REGION_POLITE }
        addView(error, indexOfChild(foot), below(if (turn.answer.isEmpty()) 0 else 28))
        error.finish("### The answer stopped here\n\n${turn.note}")
    }

    /** Shows at once what the turn has so far. */
    fun restore() {
        if (turn.results != null) showResults() else if (turn.answer.isNotEmpty()) answer.finish(turn.answer.toString())
        if (turn.done) finish()
    }

    fun showResults() {
        val results = turn.results ?: return
        fun text(words: String, size: Int, line: Int, color: Int, space: Int) = answer.addView(context.words(size, line, color).apply {
            text = words
            setPadding(dp(SIDE), 0, dp(SIDE), 0)
        }, below(space))
        answer.removeAllViews()
        text("Five engines run the same model and get the same questions. You see how much each one writes in one second.", 17, 26, R.color.ink, 0)
        val now = Mode.entries.find { it !in results }.takeIf { !turn.done }
        for (mode in Mode.entries) answer.addView(engine(mode, results[mode], mode == now), below(20))
        text("The numbers are tokens per second. A token is a short word or a part of a longer one. Guessing ahead means: " +
            "a small model guesses the next words, and the big model checks them.", 14, 20, R.color.dim, 20)
    }

    /** One engine: its name, its speed, and the text that it writes in one second. The length of the text is the chart. */
    private fun engine(mode: Mode, result: Result?, now: Boolean) = LinearLayout(context).apply {
        orientation = VERTICAL
        setPadding(dp(SIDE), 0, dp(SIDE), 0)
        val color = if (result == null && !now) R.color.dim else R.color.ink
        val speed = if (now) "testing" else if (result == null) "" else if (result.speed.tokens == 0) "failed" else "%.1f".format(result.speed.tokensPerSec)
        addView(LinearLayout(context).apply {
            addView(context.words(17, 24, color).apply { text = mode.label }, LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f))
            addView(context.words(17, 24, color, weight = 700).apply { text = speed; setPadding(dp(12), 0, 0, 0) })
        })
        if (!result?.second.isNullOrEmpty()) addView(context.words(19, 22, R.color.ink, 50, 800).apply { text = result.second }, below(3))
        contentDescription = mode.label + if (speed.isEmpty()) ", not tested yet" else if (speed[0].isDigit()) ", $speed tokens per second" else ", $speed"
        isScreenReaderFocusable = true
        for (i in 0 until childCount) getChildAt(i).importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO_HIDE_DESCENDANTS
    }

    /** Long questions are set smaller, and very long ones show only their start until they are tapped. */
    private fun title(text: String): TextView {
        if (text.length < 90 && text.split(' ', '\n').all { it.length < 40 }) return Fitted(context, text).apply { selectable() } // a longer word would get tiny letters
        val long = text.length >= 240
        val view = context.words(if (long) 17 else 20, 26, R.color.ink, 75, 700)
        view.text = text
        view.isAccessibilityHeading = true
        view.setPadding(dp(SIDE), 0, dp(SIDE), 0)
        if (!long) view.selectable() else {
            view.maxLines = 6
            view.ellipsize = TextUtils.TruncateAt.END
            view.background = context.touch(R.color.pressed)
            view.setOnClickListener { view.maxLines = Int.MAX_VALUE; view.setOnClickListener(null); view.background = null; view.selectable() }
        }
        return view
    }
}
