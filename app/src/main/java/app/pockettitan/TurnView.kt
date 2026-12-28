package app.pockettitan

import android.annotation.SuppressLint
import android.content.Context
import android.text.TextUtils
import android.view.Gravity
import android.view.View
import android.view.ViewTreeObserver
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
    private val note = context.words(14, 20, R.color.dim).apply { accessibilityLiveRegion = ACCESSIBILITY_LIVE_REGION_POLITE; setPadding(0, dp(8), 0, dp(8)) }
    private val copy = context.copyButton("Copy the answer") { plain(turn.answer) }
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
        answer.finish()
        val nothing = turn.answer.isEmpty()
        copy.visibility = if (nothing) GONE else VISIBLE
        foot.visibility = if (turn.failed && nothing) GONE else VISIBLE
        note.text = if (turn.failed) "Not finished" else turn.note // after it is visible, or TalkBack does not read it out
        if (!turn.failed) return
        val error = AnswerView(context).apply { accessibilityLiveRegion = ACCESSIBILITY_LIVE_REGION_POLITE }
        addView(error, below(if (nothing) 0 else 12))
        error.finish("### ${if (nothing) "There is no answer" else "The answer stopped here"}\n\n${turn.note}")
    }

    /** Shows at once what the turn has so far. */
    fun restore() {
        if (turn.results != null) return showResults()
        if (turn.answer.isNotEmpty()) answer.write(turn.answer.toString())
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
        val speed = if (now) "testing" else if (result == null) (if (turn.done) "not tested" else "") else if (result.speed.tokens == 0) "failed" else "%.1f".format(result.speed.tokensPerSec)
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
    private fun title(text: String): View {
        if (text.length < 90 && '\n' !in text && text.split(' ').all { it.length < 40 }) return Fitted(context, text).apply { selectable() } // a longer word would get tiny letters
        val long = text.length >= 240
        val view = context.words(if (long) 17 else 20, 26, R.color.ink, 75, 700)
        view.text = text
        view.isAccessibilityHeading = true
        view.setPadding(dp(SIDE), 0, dp(SIDE), dp(12)) // these letters are not large enough to stand out without more space
        if (!long) return view.apply { selectable() }
        val all = context.plainButton("Show all", 14) {}
        view.maxLines = 6
        view.ellipsize = TextUtils.TruncateAt.END
        view.contentDescription = text
        view.background = context.touch(SIDE)
        fun open() {
            all.visibility = GONE
            view.maxLines = Int.MAX_VALUE
            view.text = text
            view.setOnClickListener(null)
            view.isClickable = false
            view.background = null
            view.selectable()
        }
        view.setOnClickListener { open() }
        all.setOnClickListener { open() }
        view.viewTreeObserver.addOnPreDrawListener(object : ViewTreeObserver.OnPreDrawListener {
            /** Before it is seen: ends the text behind a whole word, or shows it all if it has room. */
            override fun onPreDraw(): Boolean {
                val lines = view.layout ?: return true
                view.viewTreeObserver.removeOnPreDrawListener(this)
                val last = lines.lineCount - 1
                if (lines.getEllipsisCount(last) == 0) { open(); return false }
                val start = text.take(lines.getLineStart(last) + lines.getEllipsisStart(last)).dropLastWhile { !it.isWhitespace() }.trimEnd()
                if (start.isNotEmpty()) view.text = "$start…"
                return false
            }
        })
        return LinearLayout(context).apply {
            orientation = VERTICAL
            addView(view)
            addView(all, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT).apply { leftMargin = dp(SIDE - 12); topMargin = -dp(12) })
        }
    }
}

/** What an engine says about an error, as one sentence. */
fun sentence(message: String?) = message?.trim()?.removeSuffix(".")?.ifEmpty { null }?.plus(".")

/** Why there is no answer, and what to do. The first two are what our own engine says, see chat.h. */
fun advice(message: String?) = when (message) {
    "This message is too long." -> "This question is too long. Make it shorter, then send it again."
    "This chat is full. Start a new one." -> "This chat is full. Start a new chat, then send the question again."
    else -> "${sentence(message) ?: "The engine stopped and gave no reason."} Start a new chat, then send the question again."
} + " It is still in the text field."
