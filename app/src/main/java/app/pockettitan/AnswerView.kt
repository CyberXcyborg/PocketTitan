package app.pockettitan

import android.annotation.SuppressLint
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.SystemClock
import android.text.Layout
import android.text.Spannable
import android.text.SpannableString
import android.text.Spanned
import android.text.TextPaint
import android.text.style.CharacterStyle
import android.text.style.ForegroundColorSpan
import android.text.style.LeadingMarginSpan
import android.text.style.QuoteSpan
import android.text.style.RelativeSizeSpan
import android.text.style.ReplacementSpan
import android.text.style.StrikethroughSpan
import android.text.style.StyleSpan
import android.text.style.TypefaceSpan
import android.text.style.UpdateAppearance
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.Space
import android.widget.TableLayout
import android.widget.TableRow
import android.widget.TextView
import kotlin.math.roundToInt

/**
 * An answer in Markdown. New words arrive in the colours of hot titanium and cool down to the colour of the text, so a
 * fast engine leaves a long trail. Only the last block is read and set again when something is added.
 */
@SuppressLint("ViewConstructor")
class AnswerView(context: Context) : LinearLayout(context) {
    private val head = context.getColor(R.color.head)
    private val dim = context.getColor(R.color.dim)
    private val slab = context.getColor(R.color.slab)
    private val mono = resources.getFont(R.font.ubuntu_sans_mono)
    private val tints = resources.getIntArray(R.array.hot) + context.getColor(R.color.text)

    private val source = StringBuilder()
    private var last: View? = null // the view of the last block
    private var block: Block? = null
    private var above: Block? = null

    init { orientation = VERTICAL }

    /** Adds what was just written. */
    fun write(text: String) {
        source.append(text)
        read(open = true)
        cool()
    }

    /** Shows [text] at once and cold, or, without it, ends the answer that was written. */
    fun finish(text: String = "") {
        source.append(text)
        read(open = false, cold = text.isNotEmpty())
        cool()
    }

    private fun read(open: Boolean, cold: Boolean = false) {
        writing = !cold
        for (b in blocks(source, block?.at ?: 0, open)) {
            if (b.at != block?.at) { above = block; last = null }
            val view = when (b) {
                is Words -> (last as? TextView ?: context.words(17, 26, R.color.text).apply { selectable() }).also { set(it, b) }
                is Code -> (last as? CodeView ?: CodeView()).also { it.set(b) }
                is Table -> (last as? TableView)?.takeIf { it.columns == b.rows[0].size } ?: TableView(b.rows[0].size)
                is Break -> last as? Space ?: Space(context)
            }
            if (view is TableView) view.set(b as Table)
            if (view !== last) {
                last?.let(::removeView)
                addView(view, LayoutParams(LayoutParams.MATCH_PARENT, if (b is Break) 0 else LayoutParams.WRAP_CONTENT))
            }
            (view.layoutParams as LayoutParams).let { p -> gap(above, b).let { if (p.topMargin != it) { p.topMargin = it; view.requestLayout() } } }
            last = view
            block = b
        }
    }

    private fun gap(above: Block?, b: Block): Int = dp(when {
        above == null -> 0
        above is Words && above.kind == Kind.HEADING -> 6
        b is Break -> 0
        b is Words && b.kind == Kind.HEADING || above is Break -> 28
        b is Words && b.kind == Kind.ITEM && above is Words && above.kind == Kind.ITEM -> 9
        b !is Words || above !is Words -> 18
        else -> 14
    })

    private fun set(view: TextView, b: Words) {
        val look = b.kind to b.level
        if (view.tag != look) {
            view.tag = look
            val big = b.kind == Kind.HEADING && b.level < 4
            view.typeface = resources.getFont(if (big) R.font.headline else R.font.text)
            if (b.kind == Kind.HEADING && !big) view.setTypeface(view.typeface, Typeface.BOLD)
            view.textSize = if (!big) 17f else if (b.level < 3) 22f else 19f
            view.setTextColor(context.getColor(if (b.kind == Kind.HEADING || b.kind == Kind.FORMULA) R.color.head else R.color.text))
            view.setPadding(dp(SIDE), 0, dp(SIDE), 0)
            view.isAccessibilityHeading = b.kind == Kind.HEADING
        }
        val text = styled(b.text, bold = b.kind != Kind.HEADING)
        val step = dp(24)
        val margin = when (b.kind) {
            Kind.ITEM -> Marker(b.marker, b.level * step, if (b.marker == "•") dp(18) else maxOf(dp(28), dp(10) * b.marker.length), dim)
            Kind.QUOTE -> QuoteSpan(dim, dp(2), dp(14))
            Kind.FORMULA -> LeadingMarginSpan.Standard((b.level + 1) * step)
            Kind.HEADING -> null
            Kind.TEXT -> LeadingMarginSpan.Standard(b.level * step)
        }
        if (margin != null && text.isNotEmpty()) text.setSpan(margin, 0, text.length, Spanned.SPAN_INCLUSIVE_INCLUSIVE)
        put(view, text)
    }

    private fun styled(s: Styled, bold: Boolean = true) = SpannableString(s.text).apply {
        for ((style, from, to) in s.ranges) for (span in when (style) {
            Style.BOLD -> if (bold) listOf(StyleSpan(Typeface.BOLD), ForegroundColorSpan(head)) else emptyList()
            Style.ITALIC -> listOf(StyleSpan(Typeface.ITALIC))
            Style.STRIKE -> listOf(StrikethroughSpan())
            Style.CODE -> listOf(TypefaceSpan(mono), RelativeSizeSpan(.94f), ForegroundColorSpan(head))
        }) { // with the space behind it: Android finds the right places to break a word only if both look the same
            val end = if (span is StyleSpan && s.text.getOrNull(to) == ' ') to + 1 else to
            setSpan(span, from, end, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        }
    }

    /** Code that fits into the screen: a long line goes on below. A drawing must keep its lines, so its letters get smaller. */
    private inner class CodeView : LinearLayout(context) {
        private val name = context.words(14, 20, R.color.dim)
        private val text = context.words(14, 21, R.color.text, R.font.ubuntu_sans_mono)
        private val normal = text.textSize
        private val letter = text.paint.measureText("a".repeat(100)) / 100 // all are equally wide; the result is rounded up
        private val half = resources.displayMetrics.run { minOf(widthPixels, heightPixels) } / 2f
        private var drawing = 0f // its width in text sizes, 0 for code

        init {
            orientation = VERTICAL
            setBackgroundColor(slab)
            setPadding(0, dp(2), 0, dp(16))
            text.selectable()
            text.setPadding(dp(SIDE), 0, dp(SIDE), 0)
            addView(LinearLayout(context).apply {
                gravity = Gravity.CENTER_VERTICAL
                setPadding(dp(SIDE), 0, dp(SIDE) - dp(12), 0)
                addView(name, LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f))
                addView(context.copyButton { text.text })
            })
            addView(HorizontalScrollView(context).apply {
                isHorizontalScrollBarEnabled = false
                isHorizontalFadingEdgeEnabled = true // shows that there is more
                addView(text)
            })
        }

        fun set(b: Code) {
            name.text = b.language.replaceFirstChar { it.uppercase() }
            val picture = isDrawing(b.text)
            put(text, SpannableString(b.text).apply {
                for (r in COMMENT.findAll(b.text)) setSpan(ForegroundColorSpan(dim), r.range.first, r.range.last + 1, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                if (!picture) for (r in LINE.findAll(b.text)) { // 3 letters, because code itself moves in by 2 or 4
                    val from = minOf((r.groupValues[1].length + 3) * letter, half)
                    setSpan(Rest(from.roundToInt(), letter.roundToInt(), dp(1), dim), r.range.first, r.range.last + 1, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                    if (r.value.length * letter > 2 * (half - dp(SIDE))) for (i in places(r.value).map { r.range.first + it }) setSpan(Place(letter.roundToInt()), i, i + 1, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                }
            })
            drawing = if (picture) Layout.getDesiredWidth(text.text, text.paint) / text.textSize else 0f
        }

        override fun onMeasure(w: Int, h: Int) {
            val width = MeasureSpec.getSize(w)
            val size = if (drawing > 0) ((width - 2 * dp(SIDE)) / drawing).coerceIn(normal / 2, normal) else normal
            if (text.textSize != size) {
                text.setTextSize(TypedValue.COMPLEX_UNIT_PX, size)
                text.lineHeight = (size * 21 / 14).roundToInt()
            }
            val most = if (drawing > 0) Int.MAX_VALUE else width
            if (text.maxWidth != most) text.maxWidth = most
            super.onMeasure(w, h)
        }
    }

    private class Cell(val source: Styled, val word: Float, val line: Float) // its longest word and line, in text sizes

    /** A table that fits into the screen, with smaller letters if its words need that. Moves sideways only if nothing else helps. */
    private inner class TableView(val columns: Int) : HorizontalScrollView(context) {
        private val table = TableLayout(context)
        private val gap = dp(if (columns < 4) 16 else 10)
        private var fitted = 0 // the space that the columns share now

        init {
            isHorizontalScrollBarEnabled = false
            isHorizontalFadingEdgeEnabled = true // shows that there is more
            table.dividerDrawable = GradientDrawable().apply { setColor(slab); setSize(1, dp(1)) }
            table.showDividers = SHOW_DIVIDER_MIDDLE
            table.setPadding(dp(SIDE), 0, dp(SIDE), 0)
            addView(table)
        }

        fun set(b: Table) = b.rows.forEachIndexed { r, cells ->
            val row = table.getChildAt(r) as TableRow? ?: TableRow(context).also(table::addView)
            cells.forEachIndexed { c, cell ->
                val view = row.getChildAt(c) as TextView? ?: context.words(15, 22, if (r == 0) R.color.head else R.color.text).apply {
                    if (r == 0) setTypeface(typeface, Typeface.BOLD)
                    selectable()
                    setPadding(0, dp(10), if (c < columns - 1) gap else 0, dp(10))
                    row.addView(this)
                }
                if ((view.tag as Cell?)?.source == cell) return@forEachIndexed
                val text = styled(cell)
                fun width(from: Int, to: Int) = Layout.getDesiredWidth(text, from, to, view.paint) / view.textSize
                view.tag = Cell(cell, WORD.findAll(text).maxOfOrNull { width(it.range.first, it.range.last + 1) } ?: 0f, width(0, text.length))
                put(view, text)
                fitted = 0
                requestLayout()
            }
        }

        override fun onMeasure(w: Int, h: Int) {
            val room = MeasureSpec.getSize(w) - 2 * dp(SIDE) - (columns - 1) * gap
            if (room != fitted) fit(room)
            super.onMeasure(w, h)
        }

        private fun fit(room: Int) {
            fitted = room
            val rows = List(table.childCount) { r -> (table.getChildAt(r) as TableRow).let { row -> List(columns) { row.getChildAt(it) as TextView } } }
            fun widest(of: (Cell) -> Float) = List(columns) { c -> rows.maxOf { of(it[c].tag as Cell) } }
            val words = widest(Cell::word)
            val sizes = listOf(15f, 13.5f, 12f).map { TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, it, resources.displayMetrics) }
            val space = room - 2f * columns // each column is rounded up
            val size = sizes.find { words.sum() * it <= space } ?: sizes.last()
            val parts = words.map { minOf(it, 5f) } // long words may break if the table fits then
            val whole = words.sum() * size <= space || parts.sum() * size > space
            val widths = if (whole) columnWidths(words, widest(Cell::line), space / size) else columnWidths(parts, words, space / size)
            for (row in rows) row.forEachIndexed { c, view ->
                if (view.textSize != size) {
                    view.setTextSize(TypedValue.COMPLEX_UNIT_PX, size)
                    view.lineHeight = (size * 22 / 15).roundToInt()
                }
                view.hyphenationFrequency = if (whole) Layout.HYPHENATION_FREQUENCY_NONE else Layout.HYPHENATION_FREQUENCY_FULL
                val width = (widths[c] * size).toInt() + 2 + view.paddingRight
                if (view.maxWidth != width) view.width = width
            }
        }
    }

    // Hot words

    private class Ink(var color: Int) : CharacterStyle(), UpdateAppearance {
        override fun updateDrawState(p: TextPaint) { p.color = color }
    }
    private class Hot(val view: TextView, val from: Int, val to: Int, val born: Long, val ink: Ink)
    private val hot = ArrayList<Hot>()
    private val cooler = Runnable { cool() }
    private var writing = false

    /** Gives [view] its new text. What is longer than before counts as new. */
    private fun put(view: TextView, text: SpannableString) {
        val before = view.length()
        view.setText(text, TextView.BufferType.SPANNABLE)
        if (writing && text.length > before) hot += Hot(view, before, text.length, SystemClock.uptimeMillis(), Ink(tints[0]))
    }

    private fun cool() {
        val now = SystemClock.uptimeMillis()
        val each = hot.iterator()
        while (each.hasNext()) {
            val h = each.next()
            val text = h.view.text as Spannable
            val age = (now - h.born) / COOLING * (tints.size - 1)
            val from = minOf(h.from, text.length)
            val to = minOf(h.to, text.length)
            if (age >= tints.size - 1 || from == to) { text.removeSpan(h.ink); each.remove(); continue }
            h.ink.color = mix(tints[age.toInt()], tints[age.toInt() + 1], age % 1)
            text.setSpan(h.ink, from, to, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        }
        removeCallbacks(cooler)
        if (hot.isNotEmpty()) postDelayed(cooler, 80) // while words come, they set the pace, so that there are no extra pictures to draw
    }

    private companion object {
        const val COOLING = 1400f // ms
        val WORD = Regex("""\S+""")
        val LINE = Regex("""(?m)^([ \t]*)\S.*$""")
        val COMMENT = Regex("""(?m)^\s*(#(?!include|define|if|endif|pragma)|//|--\s).*$""")
        fun mix(a: Int, b: Int, part: Float) = Color.valueOf(a).components.zip(Color.valueOf(b).components) { x, y -> x + (y - x) * part }
            .let { (r, g, b) -> Color.rgb(r, g, b) }
    }
}

/**
 * How wide the columns of a table get. None gets less than its [least]. Short ones get all they [want], and long ones share
 * what is left of the [room].
 */
fun columnWidths(least: List<Float>, want: List<Float>, room: Float): List<Float> {
    fun upTo(limit: Float) = least.zip(want) { l, w -> maxOf(l, minOf(w, limit)) }
    var low = 0f
    var high = room
    repeat(20) {
        val half = (low + high) / 2
        if (upTo(half).sum() > room) high = half else low = half
    }
    return upTo(low)
}

/** What stands before a list item, in the free space left of its text. */
private class Marker(val sign: String, val indent: Int, val width: Int, val color: Int) : LeadingMarginSpan {
    override fun getLeadingMargin(first: Boolean) = indent + width
    override fun drawLeadingMargin(c: Canvas, p: Paint, x: Int, dir: Int, top: Int, base: Int, bottom: Int, text: CharSequence, start: Int, end: Int, first: Boolean, l: Layout) {
        if (start != 0) return
        val before = p.color
        p.color = color
        c.drawText(sign, (x + dir * indent).toFloat(), base.toFloat(), p)
        p.color = before
    }
}

/** A box or a table made of signs, not code: it is only right if its lines stay whole. */
fun isDrawing(code: String) = DRAWING.containsMatchIn(code)
private val DRAWING = Regex("""[┌╭┏╔]|[+|] ?:?(---|===)|--[+|]""")

/** Signs in long words of code where the line may go on below: open brackets, dots and commas, but none of a text in quotes. */
fun places(line: String) = LONG.findAll(line).flatMap { word -> SIGN.findAll(word.value).filter { it.groupValues[1].isEmpty() }.map { word.range.first + it.range.first } }.toList()
private val LONG = Regex("""\S{20,}""") // shorter ones have room in any line
private val SIGN = Regex("""(["'`])\S*?(?:(?<!\\)\1|$)|(?<=[\w)\]'"])(?:[(\[]|,(?=\S)|\.(?=[A-Za-z_]))""")

/** Lets a line end at this sign. The text stays the same, unlike with a hidden space, so copied code still runs. */
private class Place(val width: Int) : ReplacementSpan() {
    override fun getSize(p: Paint, text: CharSequence, start: Int, end: Int, m: Paint.FontMetricsInt?): Int {
        if (m != null) p.getFontMetricsInt(m)
        return width
    }
    override fun draw(c: Canvas, text: CharSequence, start: Int, end: Int, x: Float, top: Int, y: Int, bottom: Int, p: Paint) {
        for (s in (text as Spanned).getSpans(start, end, CharacterStyle::class.java)) s.updateDrawState(p as TextPaint) // Android leaves out the colours here
        c.drawText(text, start, end, x, y.toFloat(), p)
    }
}

/** The rest of a line of code that did not fit: it goes on below, [indent] from the left, beside a thin line. */
private class Rest(val indent: Int, val gap: Int, val width: Int, val color: Int) : LeadingMarginSpan {
    override fun getLeadingMargin(first: Boolean) = if (first) 0 else indent
    override fun drawLeadingMargin(c: Canvas, p: Paint, x: Int, dir: Int, top: Int, base: Int, bottom: Int, text: CharSequence, start: Int, end: Int, first: Boolean, l: Layout) {
        if (first) return
        val before = p.color
        p.color = color
        val at = (x + dir * (indent - gap)).toFloat()
        c.drawRect(at, top.toFloat(), at + dir * width, bottom.toFloat(), p)
        p.color = before
    }
}

/** A button of nothing but its word. */
fun Context.plainButton(label: String, color: Int, tap: (View) -> Unit) = Button(this, null, 0, android.R.style.Widget_DeviceDefault_Button_Borderless).apply {
    text = label
    isAllCaps = false
    typeface = Typeface.create(resources.getFont(R.font.text), Typeface.BOLD)
    setTextColor(context.getColor(color))
    minWidth = dp(48); minimumWidth = dp(48); minHeight = dp(48); minimumHeight = dp(48)
    setPadding(dp(12), 0, dp(12), 0)
    setOnClickListener(tap)
}

fun Context.copyButton(text: () -> CharSequence) = plainButton("Copy", R.color.dim) {
    getSystemService(ClipboardManager::class.java).setPrimaryClip(ClipData.newPlainText("PocketTitan", text().toString()))
}.apply { textSize = 14f }
