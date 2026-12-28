package app.pockettitan

import android.annotation.SuppressLint
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.Typeface
import android.graphics.drawable.ColorDrawable
import android.graphics.drawable.LayerDrawable
import android.graphics.drawable.RippleDrawable
import android.graphics.drawable.StateListDrawable
import android.graphics.fonts.Font
import android.graphics.fonts.FontFamily
import android.graphics.fonts.FontStyle
import android.graphics.text.LineBreaker
import android.os.Build
import android.text.Layout
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.TextPaint
import android.text.style.LeadingMarginSpan
import android.text.style.LineHeightSpan
import android.text.style.MetricAffectingSpan
import android.text.style.StyleSpan
import android.text.style.TypefaceSpan
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.TextView
import kotlin.math.roundToInt

/** Free space left and right of the text, in dp. */
const val SIDE = 20
/** Digits that stand on the line and are all equally wide, so that a number that changes does not move. */
private const val DIGITS = "'lnum','tnum'"

fun Context.dp(v: Number) = (v.toFloat() * resources.displayMetrics.density).roundToInt()
fun View.dp(v: Number) = context.dp(v)
fun Context.sp(v: Float) = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, v, resources.displayMetrics)
/** The height of the window in dp. */
val Context.high get() = getSystemService(WindowManager::class.java).currentWindowMetrics.bounds.height() / resources.displayMetrics.density
/** The phone lies on its side: then everything takes less height. */
val Context.low get() = high < 480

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
    face(if (weight != 400) listOf(font(R.font.serif, axes(weight), FontStyle.FONT_WEIGHT_MAX)) // or the phone's setting for bold text makes it bolder, and too wide
        else listOf(font(R.font.serif, axes(400)), font(R.font.serif, axes(700), 700),
            font(R.font.serif_italic, axes(400), 400, FontStyle.FONT_SLANT_ITALIC), font(R.font.serif_italic, axes(700), 700, FontStyle.FONT_SLANT_ITALIC)))
}

/** Bold words in a text. With the phone's setting for bold text all the others are bold already. */
fun Context.bold(width: Int = 90) =
    if (resources.configuration.fontWeightAdjustment in 1..FontStyle.FONT_WEIGHT_MAX) TypefaceSpan(face(width, 900)) else StyleSpan(Typeface.BOLD)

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
    if (Build.VERSION.SDK_INT >= 35) useBoundsForWidth = false // or a line that is as wide as its room breaks
}

/** Text to mark and copy. Without the grey box that Android draws over all of it while a keyboard moves the focus. */
fun TextView.selectable() {
    setTextIsSelectable(true)
    defaultFocusHighlightEnabled = false
}

/** What a button shows: its own area in another colour under a finger, and a line under its word, [side] dp from the edges, with the focus of a keyboard. */
fun Context.touch(side: Int, cloth: Boolean = false): RippleDrawable {
    val line = LayerDrawable(arrayOf(ColorDrawable(getColor(if (cloth) R.color.on_cloth else R.color.ink)))).apply {
        setLayerGravity(0, Gravity.BOTTOM or Gravity.FILL_HORIZONTAL)
        setLayerHeight(0, dp(2))
        setLayerInset(0, dp(side), 0, dp(side), dp(6))
    }
    val focus = StateListDrawable().apply { addState(intArrayOf(android.R.attr.state_focused), line) }
    return RippleDrawable(ColorStateList.valueOf(getColor(if (cloth) R.color.pressed_cloth else R.color.pressed)), focus, ColorDrawable(Color.WHITE))
}

private val ruler = TextPaint(Paint.LINEAR_TEXT_FLAG).apply { fontFeatureSettings = DIGITS; textSize = 100f }

/** How wide [text] is at size 1. */
fun Context.measure(text: String, width: Int, weight: Int, size: Int): Float {
    ruler.typeface = face(width, weight, size)
    return ruler.getRunAdvance(text, 0, text.length, 0, text.length, false, text.length) / ruler.textSize
}

/** Big letters packed into the width of the screen, in lines that stand as close as their letters allow. Those of the [first] screen may take more room. */
@SuppressLint("ViewConstructor", "AppCompatCustomView")
class Fitted(context: Context, private val words: String, private val first: Boolean = false) : TextView(context) {
    private var room = 0
    private var budget = 0f // of height, in dp

    init {
        text = words
        contentDescription = words // without the ends of the lines
        isAccessibilityHeading = true
        setTextColor(context.getColor(R.color.ink))
        steady()
        setPadding(dp(SIDE), 0, 0, 0) // the room ends before the right edge, too, but a line must not break there
        includeFontPadding = false
        isFallbackLineSpacing = false
    }

    override fun onMeasure(w: Int, h: Int) {
        val now = MeasureSpec.getSize(w) - 2 * dp(SIDE)
        val high = context.high
        val height = if (first && !context.low) minOf(300f, .36f * high) else minOf(150f, .18f * high)
        if (now > 0 && (now != room || height != budget)) { room = now; budget = height; text = pack() }
        super.onMeasure(w, h)
    }

    /** What is copied has spaces where the lines end here, as it was typed. */
    override fun onTextContextMenuItem(id: Int): Boolean {
        val marked = if (hasSelection()) text.substring(minOf(selectionStart, selectionEnd), maxOf(selectionStart, selectionEnd)).replace('\n', ' ') else ""
        if (id == android.R.id.shareText) {
            context.startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT, marked), null))
            return true
        }
        return super.onTextContextMenuItem(id).also { // it also ends the marking
            if (id == android.R.id.copy) context.getSystemService(ClipboardManager::class.java).setPrimaryClip(ClipData.newPlainText("PocketTitan", marked))
        }
    }

    private class Letter(val left: Float, val right: Float, val up: Int, val down: Int)

    private fun pack(): CharSequence {
        val dp = resources.displayMetrics.density
        val top = if (context.low) 56f else if (first) 104f else 72f
        val lines = fitted(words, room / dp, top, budget, context.sp(24f) / dp) { text, width -> context.measure(text, width, 800, 60) }
        val out = SpannableStringBuilder()
        val paint = TextPaint(Paint.LINEAR_TEXT_FLAG).apply { fontFeatureSettings = DIGITS }
        val ink = Rect()
        var above = emptyList<Letter>()
        lines.forEachIndexed { i, line ->
            paint.typeface = context.face(line.width, 800, 60)
            paint.textSize = 1000f
            paint.getTextBounds(line.text, 0, line.text.length, ink)
            paint.textSize = minOf(top * dp, room * 1000f / ink.width()) // the letters themselves fill the room, without the space beside the first and the last
            val left = ink.left * paint.textSize / 1000
            val letters = letters(line.text, paint, -left)
            val gap = maxOf(5f, .085f * maxOf(line.size, lines[maxOf(i - 1, 0)].size)) * dp
            var up = 0f
            for (a in above) for (b in letters) if (a.left < b.right + 3 * dp && b.left < a.right + 3 * dp) up = maxOf(up, a.down + b.up + gap)
            if (i == 0) up = (letters.maxOfOrNull { it.up } ?: 0).toFloat()
            val down = if (i == lines.lastIndex) (letters.maxOfOrNull { it.down } ?: 0) + dp(4) else 0
            val from = out.length
            out.append(line.text)
            if (i < lines.lastIndex) out.append('\n')
            out.setSpan(Row(paint.typeface, paint.textSize, up.roundToInt(), down), from, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            out.setSpan(LeadingMarginSpan.Standard(-left.roundToInt()), from, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            above = letters
        }
        return out
    }

    private fun letters(line: String, paint: Paint, from: Float): List<Letter> {
        val widths = FloatArray(line.length).also { paint.getTextWidths(line, it) }
        val box = Rect()
        var x = from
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

    /** Two lines stand evenly above and below where one would stand. */
    override fun getBaseline() = super.getBaseline() + (lineCount - 1) * lineHeight / 2
}
