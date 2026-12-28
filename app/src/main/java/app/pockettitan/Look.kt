package app.pockettitan

import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Paint
import android.graphics.Typeface
import android.graphics.drawable.ColorDrawable
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.LayerDrawable
import android.graphics.drawable.RippleDrawable
import android.graphics.drawable.StateListDrawable
import android.graphics.fonts.Font
import android.graphics.fonts.FontFamily
import android.graphics.fonts.FontStyle
import android.graphics.text.LineBreaker
import android.os.Build
import android.text.Layout
import android.text.TextPaint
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
private val faces = HashMap<Int, Typeface>()

private fun Context.font(file: Int, axes: String, weight: Int = 400, slant: Int = FontStyle.FONT_SLANT_UPRIGHT) =
    Font.Builder(files.getOrPut(file) { Font.Builder(resources, file).build() }) // all share the bytes of the file
        .setFontVariationSettings(axes).setWeight(weight).setSlant(slant).build()

private fun face(fonts: List<Font>) = Typeface.CustomFallbackBuilder(
    FontFamily.Builder(fonts[0]).apply { fonts.drop(1).forEach(::addFont) }.build()).build()

/** The letters of the app. Only weight 400 has a bold and an italic beside it. */
fun Context.face(weight: Int = 400) = faces.getOrPut(weight) {
    fun axes(weight: Int, slant: Int = 0) = "'wght' $weight, 'slnt' $slant"
    face(if (weight != 400) listOf(font(R.font.commissioner, axes(weight), FontStyle.FONT_WEIGHT_MAX)) // or the phone's setting for bold text makes it bolder, and too wide
        else listOf(font(R.font.commissioner, axes(400)), font(R.font.commissioner, axes(680), 700),
            font(R.font.commissioner, axes(400, -12), 400, FontStyle.FONT_SLANT_ITALIC), font(R.font.commissioner, axes(680, -12), 700, FontStyle.FONT_SLANT_ITALIC)))
}

/** Bold words in a text. With the phone's setting for bold text all the others are bold already. */
fun Context.bold() =
    if (resources.configuration.fontWeightAdjustment in 1..FontStyle.FONT_WEIGHT_MAX) TypefaceSpan(face(900)) else StyleSpan(Typeface.BOLD)

/** The letters for code, all equally wide. */
fun Context.mono() = faces.getOrPut(0) { face(listOf(font(R.font.ubuntu_sans_mono, "'wght' 400"))) }

fun Context.words(size: Int, line: Int, color: Int, weight: Int = 400) = TextView(this).apply {
    typeface = face(weight)
    textSize = size.toFloat()
    lineHeight = (textSize * line / size).roundToInt() // in step with the letters: Android enlarges big ones less than small ones
    setTextColor(context.getColor(color))
    steady()
}

/** An area with round corners, [radius] in dp, and with a thin line around it if [line]. */
fun Context.area(color: Int, radius: Int, line: Boolean = false) = GradientDrawable().apply {
    setColor(getColor(color))
    cornerRadius = dp(radius).toFloat()
    if (line) setStroke(dp(1), getColor(R.color.line))
}

/** [shape] that gets darker under a finger. */
fun Context.pressable(shape: Drawable) = RippleDrawable(ColorStateList.valueOf(getColor(R.color.pressed)), shape, null)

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

/** What a button without an area of its own shows: one under a finger, and a line under its word, [side] dp from the edges, with the focus of a keyboard. */
fun Context.touch(side: Int): RippleDrawable {
    val line = LayerDrawable(arrayOf(ColorDrawable(getColor(R.color.accent)))).apply {
        setLayerGravity(0, Gravity.BOTTOM or Gravity.FILL_HORIZONTAL)
        setLayerHeight(0, dp(2))
        setLayerInset(0, dp(side), 0, dp(side), dp(6))
    }
    val focus = StateListDrawable().apply { addState(intArrayOf(android.R.attr.state_focused), line) }
    return RippleDrawable(ColorStateList.valueOf(getColor(R.color.pressed)), focus, area(R.color.page, 12))
}

private val ruler = TextPaint(Paint.LINEAR_TEXT_FLAG).apply { fontFeatureSettings = DIGITS; textSize = 100f }

/** How wide [text] is at size 1. */
fun Context.measure(text: String, weight: Int): Float {
    ruler.typeface = face(weight)
    return ruler.measureText(text) / ruler.textSize
}
