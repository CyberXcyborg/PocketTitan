package app.pockettitan

import android.annotation.SuppressLint
import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.Typeface
import android.graphics.drawable.ColorDrawable
import android.graphics.drawable.RippleDrawable
import android.graphics.fonts.Font
import android.graphics.fonts.FontFamily
import android.graphics.fonts.FontStyle
import android.graphics.text.LineBreaker
import android.os.Build
import android.text.Layout
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.TextPaint
import android.text.style.LineHeightSpan
import android.text.style.MetricAffectingSpan
import android.util.TypedValue
import android.view.View
import android.widget.TextView
import kotlin.math.roundToInt

/** Free space left and right of the text, in dp. */
const val SIDE = 20
/** Digits that stand on the line and are all equally wide, so that a number that changes does not move. */
private const val DIGITS = "'lnum','tnum'"

fun Context.dp(v: Number) = (v.toFloat() * resources.displayMetrics.density).roundToInt()
fun View.dp(v: Number) = context.dp(v)
fun Context.sp(v: Float) = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, v, resources.displayMetrics)

private val files = HashMap<Int, Font>()
private val faces = HashMap<List<Int>, Typeface>()

private fun Context.font(file: Int, axes: String, weight: Int = 400, slant: Int = FontStyle.FONT_SLANT_UPRIGHT) =
    Font.Builder(files.getOrPut(file) { Font.Builder(resources, file).build() }) // all share the bytes of the file
        .setFontVariationSettings(axes).setWeight(weight).setSlant(slant).build()

private fun face(fonts: List<Font>) = Typeface.CustomFallbackBuilder(
    FontFamily.Builder(fonts[0]).apply { fonts.drop(1).forEach(::addFont) }.build()).build()

/** The letters of the app: [width] 50 to 150, [weight] 400 to 900, drawn for this [size] in sp. Only weight 400 has a bold and an italic beside it. */
fun Context.face(width: Int = 90, weight: Int = 400, size: Int = 17) = faces.getOrPut(listOf(width, weight, size)) {
    fun axes(weight: Int) = "'wdth' $width, 'wght' $weight, 'opsz' ${size.coerceIn(14, 60)}"
    val upright = font(R.font.serif, axes(weight), weight)
    face(if (weight != 400) listOf(upright) else listOf(upright, font(R.font.serif, axes(700), 700),
        font(R.font.serif_italic, axes(400), 400, FontStyle.FONT_SLANT_ITALIC), font(R.font.serif_italic, axes(700), 700, FontStyle.FONT_SLANT_ITALIC)))
}

/** The letters for code, all equally wide: [width] 62 to 100. */
fun Context.mono(width: Int = 100) = faces.getOrPut(listOf(width)) { face(listOf(font(R.font.mono, "'wdth' $width"))) }

fun Context.words(size: Int, line: Int, color: Int, width: Int = 90, weight: Int = 400) = TextView(this).apply {
    typeface = face(width, weight, size)
    textSize = size.toFloat()
    lineHeight = (textSize * line / size).roundToInt() // in step with the letters: Android enlarges big ones less than small ones
    includeFontPadding = line > 1.3f * size // where lines stand loose, it makes the same space above the first and below the last
    setTextColor(context.getColor(color))
    steady()
}

/** For every text: digits that do not jump, and lines that stay as they are while a text grows. */
fun TextView.steady() {
    fontFeatureSettings = DIGITS
    paintFlags = paintFlags or Paint.LINEAR_TEXT_FLAG // or every letter is rounded to whole pixels, and lines get 2% too short
    breakStrategy = LineBreaker.BREAK_STRATEGY_SIMPLE // the better ones move words that stand already
    hyphenationFrequency = Layout.HYPHENATION_FREQUENCY_NONE
}

/** Text to mark and copy. Without the grey box that Android draws over all of it while a keyboard moves the focus. */
fun TextView.selectable() {
    setTextIsSelectable(true)
    defaultFocusHighlightEnabled = false
}

/** What a button shows under a finger or with the focus of a keyboard: its own area in this colour. */
fun Context.touch(color: Int) = RippleDrawable(ColorStateList.valueOf(getColor(color)), null, ColorDrawable(Color.WHITE))

private val ruler = TextPaint(Paint.LINEAR_TEXT_FLAG).apply { fontFeatureSettings = DIGITS; textSize = 100f }

/** How wide [text] is at size 1. */
fun Context.measure(text: String, width: Int, weight: Int, size: Int): Float {
    ruler.typeface = face(width, weight, size)
    return ruler.getRunAdvance(text, 0, text.length, 0, text.length, false, text.length) / ruler.textSize
}

/** Big letters packed into the width of the screen, in lines that stand as close as their letters allow. */
@SuppressLint("ViewConstructor", "AppCompatCustomView")
class Fitted(context: Context, private val words: String, private val top: Float = 72f, private val budget: Float = 150f) : TextView(context) {
    private var room = 0

    init {
        text = words
        contentDescription = words // without the ends of the lines
        isAccessibilityHeading = true
        setTextColor(context.getColor(R.color.ink))
        steady()
        setPadding(dp(SIDE), 0, dp(SIDE), 0)
        includeFontPadding = false
        isFallbackLineSpacing = false
        if (Build.VERSION.SDK_INT >= 35) useBoundsForWidth = false // or a line that is as wide as the screen breaks
    }

    override fun onMeasure(w: Int, h: Int) {
        val now = MeasureSpec.getSize(w) - 2 * dp(SIDE)
        if (now != room && now > 0) { room = now; text = pack() }
        super.onMeasure(w, h)
    }

    private class Letter(val left: Float, val right: Float, val up: Int, val down: Int)

    private fun pack(): CharSequence {
        val dp = resources.displayMetrics.density
        val lines = fitted(words, room / dp - 1, top, budget, context.sp(24f) / dp) { text, width -> context.measure(text, width, 800, 60) }
        val out = SpannableStringBuilder()
        val paint = TextPaint(Paint.LINEAR_TEXT_FLAG).apply { fontFeatureSettings = DIGITS }
        var above = emptyList<Letter>()
        lines.forEachIndexed { i, line ->
            paint.typeface = context.face(line.width, 800, 60)
            paint.textSize = line.size * dp
            val letters = letters(line.text, paint)
            val gap = maxOf(5f, .085f * maxOf(line.size, lines[maxOf(i - 1, 0)].size)) * dp
            var up = 0f
            for (a in above) for (b in letters) if (a.left < b.right + 3 * dp && b.left < a.right + 3 * dp) up = maxOf(up, a.down + b.up + gap)
            if (i == 0) up = (letters.maxOfOrNull { it.up } ?: 0).toFloat()
            val down = if (i == lines.lastIndex) (letters.maxOfOrNull { it.down } ?: 0) + dp(4) else 0
            val from = out.length
            out.append(line.text)
            if (i < lines.lastIndex) out.append('\n')
            out.setSpan(Row(paint.typeface, paint.textSize, up.roundToInt(), down), from, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            above = letters
        }
        return out
    }

    private fun letters(line: String, paint: Paint): List<Letter> {
        val widths = FloatArray(line.length).also { paint.getTextWidths(line, it) }
        val box = Rect()
        var x = 0f
        return line.indices.map { i ->
            paint.getTextBounds(line, i, line.offsetByCodePoints(i, 1), box)
            Letter(x, x + widths[i], -box.top, box.bottom).also { x += widths[i] }
        }.filter { it.right > it.left && it.up + it.down > 0 }
    }

    /** One line: its letters, and how far it stands from the line above. */
    private class Row(val face: Typeface, val size: Float, val up: Int, val down: Int) : MetricAffectingSpan(), LineHeightSpan {
        override fun updateMeasureState(p: TextPaint) { p.typeface = face; p.textSize = size }
        override fun updateDrawState(p: TextPaint) = updateMeasureState(p)
        override fun chooseHeight(text: CharSequence, start: Int, end: Int, above: Int, height: Int, m: Paint.FontMetricsInt) {
            m.ascent = -up; m.top = m.ascent
            m.descent = down; m.bottom = down
        }
    }
}

/** What the engine does. The letters get wider with its speed, as far as there is room beside the button. */
@SuppressLint("ViewConstructor", "AppCompatCustomView")
class Status(context: Context) : TextView(context) {
    /** 50 to 150, in steps of 5. */
    var wide = 50
        set(v) { if (v != field) { field = v; requestLayout() } }

    init {
        textSize = 19f
        lineHeight = (textSize * 21 / 19).roundToInt()
        setTextColor(context.getColor(R.color.live))
        steady()
    }

    override fun onMeasure(w: Int, h: Int) {
        val room = MeasureSpec.getSize(w) - paddingLeft - paddingRight - 1
        val fits = (wide downTo 50 step 5).find { context.measure(text.toString(), it, 800, 19) * textSize <= room }
        val face = context.face(fits ?: 75, 800, 19) // 75: on two lines
        if (typeface !== face) typeface = face
        super.onMeasure(w, h)
    }
}
