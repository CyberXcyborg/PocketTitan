package app.pockettitan

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapShader
import android.graphics.Canvas
import android.graphics.ColorFilter
import android.graphics.LinearGradient
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.Rect
import android.graphics.Shader
import android.graphics.drawable.Drawable
import android.graphics.text.LineBreaker
import android.text.Layout
import android.view.View
import android.widget.TextView
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlin.random.Random

/** Free space left and right of the text, in dp. */
const val SIDE = 20

fun Context.dp(v: Number) = (v.toFloat() * resources.displayMetrics.density).roundToInt()
fun View.dp(v: Number) = context.dp(v)

fun Context.words(size: Int, line: Int, color: Int, font: Int = R.font.text) = TextView(this).apply {
    typeface = resources.getFont(font)
    textSize = size.toFloat()
    lineHeight = (textSize * line / size).roundToInt() // in step with the letters: Android enlarges big ones less than small ones
    setTextColor(context.getColor(color))
    breakStrategy = LineBreaker.BREAK_STRATEGY_SIMPLE // the better ones move words that stand already while a text grows
    hyphenationFrequency = Layout.HYPHENATION_FREQUENCY_NONE
}

/** Text to mark and copy. Without the grey box that Android draws over all of it while a keyboard moves the focus. */
fun TextView.selectable() {
    setTextIsSelectable(true)
    defaultFocusHighlightEnabled = false
}

/** The plate of titanium that you write on. While the engine works, heat runs into it from the upper edge. */
class Metal(context: Context) : Drawable() {
    /** 0 is cold, 1 as hot as it gets. Steps that nobody sees are left out, because drawing takes time from the engine. */
    var heat = 0f
        set(v) { if (abs(v - field) >= .03f || v == 0f && field > 0) { field = v; invalidateSelf() } }

    private val deep = context.dp(14).toFloat()
    private val line = context.dp(1).toFloat()
    private val plate = Paint().apply { color = context.getColor(R.color.plate) }
    private val light = Paint() // falls on it from above
    private val edge = Paint().apply { color = context.getColor(R.color.plate_edge) }
    private val film = LinearGradient(0f, 0f, 0f, 1f, context.resources.getIntArray(R.array.oxide), null, Shader.TileMode.CLAMP)
    private val oxide = Paint().apply { shader = film }
    private val grain = Paint(Paint.FILTER_BITMAP_FLAG).apply { // from brushing: random dots, drawn long
        val n = 128
        val dots = IntArray(n * n) { Random.nextInt(-12, 13).let { a -> if (a < 0) -a shl 24 else a shl 24 or 0xFFFFFF } }
        shader = BitmapShader(Bitmap.createBitmap(dots, n, n, Bitmap.Config.ARGB_8888), Shader.TileMode.REPEAT, Shader.TileMode.REPEAT)
            .apply { setLocalMatrix(Matrix().apply { setScale(60f, 1f) }) }
    }
    private val fit = Matrix()

    override fun onBoundsChange(b: Rect) {
        light.shader = LinearGradient(0f, b.top.toFloat(), 0f, b.bottom.toFloat(), 0x14FFFFFF, 0x14000000, Shader.TileMode.CLAMP)
    }

    override fun draw(c: Canvas) {
        c.drawRect(bounds, plate)
        c.drawRect(bounds, light)
        val top = bounds.top.toFloat()
        val left = bounds.left.toFloat()
        val right = bounds.right.toFloat()
        c.drawRect(left, top, right, top + line, edge)
        if (heat > 0) {
            fit.setScale(1f, heat * deep)
            fit.postTranslate(0f, top)
            film.setLocalMatrix(fit)
            c.drawRect(left, top, right, top + heat * deep, oxide)
        }
        c.drawRect(bounds, grain)
    }

    override fun setAlpha(alpha: Int) = Unit
    override fun setColorFilter(filter: ColorFilter?) = Unit
    @Deprecated("Deprecated in Java") override fun getOpacity() = PixelFormat.OPAQUE
}
