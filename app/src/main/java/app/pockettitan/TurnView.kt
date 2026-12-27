package app.pockettitan

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.text.TextUtils
import android.view.Gravity
import android.view.View
import android.widget.LinearLayout
import android.widget.Space
import android.widget.TextView

/** One question with its answer, or a speed test with its results. */
class Turn(val title: String, val results: MutableMap<Mode, Speed>? = null) {
    val answer = StringBuilder()
    var note = ""
    var failed = false // then the note says why
    var view: TurnView? = null
}

/** The question as a headline, the answer under it, and a note at the end. */
@SuppressLint("ViewConstructor")
class TurnView(context: Context, private val turn: Turn) : LinearLayout(context) {
    private val answer = AnswerView(context)
    private val note = context.words(14, 20, R.color.dim).apply { accessibilityLiveRegion = ACCESSIBILITY_LIVE_REGION_POLITE }
    private val copy = context.copyButton { plain(turn.answer) }
    private val foot = LinearLayout(context).apply {
        gravity = Gravity.CENTER_VERTICAL
        setPadding(dp(SIDE), dp(10), dp(SIDE) - dp(12), 0)
        addView(note, LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f))
        addView(copy)
        visibility = INVISIBLE
    }

    init {
        orientation = VERTICAL
        setPadding(0, dp(22), 0, dp(20))
        addView(title(turn.title))
        addView(answer, LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply { topMargin = dp(12) })
        addView(foot)
        turn.view = this
    }

    /** Adds what the engine just wrote. */
    fun write(text: String) = answer.write(text)

    /** Shows the note after the last word. */
    fun finish() {
        if (turn.results == null) answer.finish()
        note.text = turn.note
        if (turn.failed) { note.textSize = 17f; note.setTextColor(context.getColor(R.color.text)) }
        copy.visibility = if (turn.answer.isEmpty()) GONE else VISIBLE
        foot.visibility = VISIBLE
    }

    /** Shows at once what the turn has so far. */
    fun restore(running: Boolean) {
        if (turn.results != null) showResults(running) else if (turn.answer.isNotEmpty()) answer.finish(turn.answer.toString())
        if (!running) finish()
    }

    fun showResults(running: Boolean) {
        val results = turn.results ?: return
        answer.removeAllViews()
        answer.addView(context.words(17, 26, R.color.text).apply {
            text = "The same model with five engines, three questions each. More tokens per second is better."
            setPadding(dp(SIDE), 0, dp(SIDE), dp(10))
        })
        val best = results.values.maxOfOrNull { it.tokensPerSec } ?: 0.0
        val now = Mode.entries.find { it !in results }.takeIf { running }
        for (mode in Mode.entries) answer.addView(bar(mode, results[mode], best, mode == now))
    }

    /** One engine: its name, its speed, and a bar as long as its share of the [best] speed. */
    private fun bar(mode: Mode, speed: Speed?, best: Double, now: Boolean) = LinearLayout(context).apply {
        orientation = VERTICAL
        setPadding(dp(SIDE), dp(12), dp(SIDE), 0)
        val own = mode == Mode.TITAN
        fun words(text: String) = context.words(17, 26, if (speed == null) R.color.dim else if (own) R.color.head else R.color.text).apply {
            this.text = text
            if (own) setTypeface(typeface, Typeface.BOLD)
        }
        addView(LinearLayout(context).apply {
            addView(words(mode.label), LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f))
            addView(words(if (now) "testing" else if (speed == null) "" else if (speed.tokens == 0) "failed" else "%.1f".format(speed.tokensPerSec)))
        })
        val part = if (speed == null || best == 0.0) 0f else (speed.tokensPerSec / best).toFloat()
        val r = dp(4).toFloat()
        addView(LinearLayout(context).apply {
            addView(View(context).apply {
                background = GradientDrawable().apply {
                    setColor(if (own) resources.getIntArray(R.array.hot)[0] else context.getColor(R.color.plate))
                    cornerRadii = floatArrayOf(0f, 0f, r, r, r, r, 0f, 0f)
                }
            }, LayoutParams(0, LayoutParams.MATCH_PARENT, part))
            addView(Space(context), LayoutParams(0, LayoutParams.MATCH_PARENT, 1 - part))
        }, LayoutParams(LayoutParams.MATCH_PARENT, dp(10)).apply { topMargin = dp(4) })
    }

    /** Long questions are set smaller, and very long ones show only their start until they are tapped. */
    private fun title(text: String): TextView {
        val view = when {
            text.length < 90 -> context.words(28, 34, R.color.head, R.font.headline)
            text.length < 240 -> context.words(21, 27, R.color.head, R.font.headline)
            else -> context.words(17, 24, R.color.head).apply { setTypeface(typeface, Typeface.BOLD) }
        }
        view.text = text
        view.isAccessibilityHeading = true
        view.setPadding(dp(SIDE), 0, dp(SIDE), 0)
        if (text.length < 240) view.selectable() else {
            view.maxLines = 6
            view.ellipsize = TextUtils.TruncateAt.END
            view.setOnClickListener { view.maxLines = Int.MAX_VALUE; view.setOnClickListener(null); view.selectable() }
        }
        return view
    }
}
