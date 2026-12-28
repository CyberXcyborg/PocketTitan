package app.pockettitan

import android.annotation.SuppressLint
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.text.Layout
import android.text.Spannable
import android.text.SpannableString
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.TextPaint
import android.text.style.CharacterStyle
import android.text.style.ForegroundColorSpan
import android.text.style.LeadingMarginSpan
import android.text.style.LineHeightSpan
import android.text.style.QuoteSpan
import android.text.style.RelativeSizeSpan
import android.text.style.ReplacementSpan
import android.text.style.StrikethroughSpan
import android.text.style.StyleSpan
import android.text.style.TabStopSpan
import android.text.style.TypefaceSpan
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

/** An answer in Markdown. Only the last block is read and set again when something is added. */
@SuppressLint("ViewConstructor")
class AnswerView(context: Context) : LinearLayout(context) {
    private val dim = context.getColor(R.color.dim)

    private val source = StringBuilder()
    private var last: View? = null // the view of the last block
    private var block: Block? = null
    private var above: Block? = null
    private val edges = arrayListOf(0) // where the text of each list level starts: what belongs to an item stands under its words

    init { orientation = VERTICAL }

    /** Adds what was just written. */
    fun write(text: String) {
        source.append(text)
        read(open = true)
    }

    /** Shows [text], or, without it, ends the answer that was written. */
    fun finish(text: String = "") {
        source.append(text)
        read(open = false)
    }

    private fun read(open: Boolean) {
        for (b in blocks(source, block?.at ?: 0, open)) {
            if (b == block) continue // or text that somebody marks would lose its mark
            if (b.at != block?.at) { above = block; last = null }
            val view = when (b) {
                is Words -> (last as? TextView ?: context.words(17, 26, R.color.ink).apply { setLineSpacing(0f, 1f); selectable() }).also { set(it, b) }
                is Code -> (last as? CodeView ?: CodeView()).also { it.set(b) }
                is Table -> ((last as? TableView)?.takeIf { it.columns == b.rows[0].size } ?: TableView(b.rows[0].size)).also { it.set(b) }
                is Break -> last as? Space ?: Space(context)
            }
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
        above is Words && above.kind == Kind.HEADING -> if (b is Code) 18 else 6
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
            view.typeface = if (big) context.face(75, 800, 23) else context.face(weight = if (b.kind == Kind.HEADING) 700 else 400)
            view.textSize = if (big) 23f else 17f
            view.includeFontPadding = false
            view.setPadding(dp(SIDE), 0, dp(SIDE), 0)
            view.isAccessibilityHeading = b.kind == Kind.HEADING
        }
        val text = styled(b.text, bold = b.kind != Kind.HEADING)
        text.lines(view.textSize * if (b.kind == Kind.HEADING && b.level < 4) 28f / 23 else 26f / 17)
        val level = if (b.kind == Kind.HEADING || b.kind == Kind.QUOTE) 0 else b.level
        while (edges.size > level + 1) edges.removeAt(edges.lastIndex)
        val margin = when (b.kind) {
            Kind.ITEM -> {
                val room = view.textSize * if (b.marker == "•") 18f / 17 else maxOf(28f / 17, context.measure(b.marker, 90, 700, 17) + .4f)
                Marker(b.marker, edges.last(), room.roundToInt(), context.face(weight = 700)).also { edges += it.getLeadingMargin(true) }
            }
            Kind.QUOTE -> QuoteSpan(dim, dp(2), dp(14))
            Kind.FORMULA -> LeadingMarginSpan.Standard(edges.last() + dp(24))
            Kind.HEADING -> null
            Kind.TEXT -> LeadingMarginSpan.Standard(edges.last())
        }
        if (margin != null) text.setSpan(margin, 0, text.length, Spanned.SPAN_INCLUSIVE_INCLUSIVE)
        view.text = text
        view.contentDescription = if (b.kind == Kind.ITEM && b.marker != "•") "${b.marker} ${b.text.text}" else null // the number is only painted
    }

    /** Every line [height] pixels high, also one with code or an emoji in it. */
    private fun Spannable.lines(height: Float) = setSpan(LineHeightSpan.Standard(height.roundToInt()), 0, length, Spanned.SPAN_INCLUSIVE_INCLUSIVE)

    private fun styled(s: Styled, bold: Boolean = true, width: Int = 90) = SpannableString(s.text).apply {
        for ((style, from, to) in s.ranges) for (span in when (style) {
            Style.BOLD -> if (bold) listOf(context.bold(width)) else emptyList()
            Style.ITALIC -> listOf(StyleSpan(Typeface.ITALIC))
            Style.STRIKE -> listOf(StrikethroughSpan())
            Style.CODE -> listOf(TypefaceSpan(context.mono(width.coerceIn(62, 80))), RelativeSizeSpan(.92f))
        }) { // with the space behind it: Android finds the right places to break a word only if both look the same
            val end = if ((style == Style.BOLD || style == Style.ITALIC) && s.text.getOrNull(to) == ' ') to + 1 else to
            setSpan(span, from, end, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        }
    }

    /**
     * Code that fits into the screen: its letters get narrower, and what is still too long goes on below. A drawing must keep
     * its lines, so its letters get smaller then. While code is being written its letters never get wider again.
     */
    private inner class CodeView : LinearLayout(context) {
        private val name = context.words(14, 20, R.color.dim)
        private val text = context.words(14, 21, R.color.ink)
        private val normal = text.textSize
        private var code = Code(0, "", "")
        private var step = 0
        private var room = 0
        private var changed = false

        init {
            orientation = VERTICAL
            setBackgroundColor(context.getColor(R.color.slab))
            setPadding(0, dp(2), 0, dp(16))
            text.selectable()
            text.setPadding(dp(SIDE), 0, dp(SIDE), 0)
            addView(LinearLayout(context).apply {
                gravity = Gravity.CENTER_VERTICAL
                setPadding(dp(SIDE), 0, dp(SIDE) - dp(12), 0)
                addView(name, LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f))
                addView(context.copyButton("Copy the code") { code.text })
            })
            addView(HorizontalScrollView(context).apply { // only a very wide drawing moves
                isHorizontalScrollBarEnabled = false
                isHorizontalFadingEdgeEnabled = true // shows that there is more
                addView(text)
            })
        }

        fun set(b: Code) {
            code = b
            name.text = LANGUAGES[b.language.lowercase()] ?: b.language.replaceFirstChar { it.uppercase() }
            changed = true
            requestLayout()
        }

        override fun onMeasure(w: Int, h: Int) {
            val now = MeasureSpec.getSize(w) - 2 * dp(SIDE)
            if (now != room) step = 0
            if (now > 0 && (now != room || changed)) { room = now; changed = false; show() }
            super.onMeasure(w, h)
        }

        private fun show() {
            var letter = 0f // the width of one at the normal size: all are equally wide
            fun width(line: String) = if (line.all { it in ' '..'~' }) line.length * letter
                else text.paint.measureText(line.replace("\t", "    ")) * normal / text.textSize
            fun widest(): Float {
                val face = context.mono(CODE_WIDTHS[step])
                if (text.typeface !== face) text.typeface = face
                letter = text.paint.measureText("a".repeat(100)) / 100 * normal / text.textSize // the result is rounded up
                return code.text.lineSequence().maxOf(::width)
            }
            var widest = widest()
            while (widest > room - 1 && step < CODE_WIDTHS.lastIndex) { step++; widest = widest() }

            val drawing = isDrawing(code.text)
            val size = if (drawing) (normal * (room - 1) / widest).coerceIn(normal / 2, normal) else normal
            if (text.textSize != size) text.setTextSize(TypedValue.COMPLEX_UNIT_PX, size)
            text.lineHeight = (size * if (drawing) 1.22f else 21f / 14).roundToInt() // as high as the font's upright lines: then boxes are closed
            text.maxWidth = if (drawing) Int.MAX_VALUE else room + 2 * dp(SIDE)
            text.text = SpannableString(code.text).apply {
                fun mark(span: Any, from: Int, to: Int) = setSpan(span, from, to, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                for (r in comments(code)) mark(ForegroundColorSpan(dim), r.first, r.last + 1)
                if ('\t' in code.text) for (i in 1..9) mark(TabStopSpan.Standard((4 * i * letter * size / normal).roundToInt()), 0, length)
                if (!drawing && widest > room - 1) for (r in LINE.findAll(code.text)) if (width(r.value) > room - 1) {
                    val from = minOf(width(r.groupValues[1]) + 3 * letter, room / 2f) // 3 letters, because code itself moves in by 2 or 4
                    mark(Rest(from.roundToInt(), letter.roundToInt(), dp(1), dim), r.range.first, r.range.last + 1)
                    for (i in places(r.value).map { r.range.first + it }) mark(Place(letter.roundToInt()), i, i + 1)
                }
            }
        }
    }

    private class Cell(val source: Styled, val step: Int, val text: Spanned, val word: Float, val line: Float) // its longest word and line, in text sizes

    /**
     * A table that is complete on the screen: its letters get narrower until the words fit, and if that is not enough every
     * row becomes a short list. While it is being written its letters never get wider again.
     */
    private inner class TableView(val columns: Int) : TableLayout(context) {
        private val gap = dp(if (columns < 4) 16 else 10)
        private val ruler = context.words(15, 22, R.color.ink) // a view, because Android makes letters bolder there if the phone is set so
        private var rows = emptyList<List<Styled>>()
        private var cells = emptyList<List<Cell>>()
        private var step = 0
        private var room = 0
        private var changed = false

        init {
            dividerDrawable = GradientDrawable().apply { setColor(context.getColor(R.color.line)); setSize(1, dp(1)) }
            showDividers = SHOW_DIVIDER_MIDDLE
            setPadding(dp(SIDE), 0, dp(SIDE), 0)
        }

        fun set(b: Table) {
            rows = b.rows
            changed = true
            requestLayout()
        }

        override fun onMeasure(w: Int, h: Int) {
            val now = MeasureSpec.getSize(w) - 2 * dp(SIDE)
            if (now != room) step = 0
            if (now > 0 && (now != room || changed)) { room = now; changed = false; show() }
            super.onMeasure(w, h)
        }

        private fun show() {
            val space = room - (columns - 1f) * gap - 2 * columns // each column is rounded up
            step = tableStep(step, space) { i ->
                cells = rows.mapIndexed { r, row -> row.mapIndexed { c, source ->
                    cells.getOrNull(r)?.get(c)?.takeIf { it.source == source && it.step == i } ?: cell(source, i, r == 0)
                } }
                widest(Cell::word).sum() * context.sp(TABLE_STEPS[i].size)
            }
            if ((getChildAt(0) is TableRow) != (step < TABLE_STEPS.size)) removeAllViews()
            if (step < TABLE_STEPS.size) showTable(space) else showList()
        }

        private fun widest(of: (Cell) -> Float) = List(columns) { c -> cells.maxOf { of(it[c]) } }

        private fun cell(source: Styled, step: Int, bold: Boolean): Cell {
            val width = TABLE_STEPS[step].width
            val text = styled(source, width = width)
            if (bold) text.setSpan(context.bold(width), 0, text.length, Spanned.SPAN_INCLUSIVE_INCLUSIVE)
            text.lines(context.sp(TABLE_STEPS[step].size) * 22 / 15)
            ruler.typeface = context.face(width, size = 15)
            fun width(from: Int, to: Int) = Layout.getDesiredWidth(text, from, to, ruler.paint) / ruler.textSize
            return Cell(source, step, text, WORD.findAll(text).maxOfOrNull { width(it.range.first, it.range.last + 1) } ?: 0f, width(0, text.length))
        }

        private fun showTable(space: Float) {
            val size = context.sp(TABLE_STEPS[step].size)
            val face = context.face(TABLE_STEPS[step].width, size = 15)
            val widths = columnWidths(widest(Cell::word), widest(Cell::line), space / size)
            cells.forEachIndexed { r, row ->
                val line = getChildAt(r) as TableRow? ?: TableRow(context).also(::addView)
                row.forEachIndexed { c, cell ->
                    val view = line.getChildAt(c) as TextView? ?: context.words(15, 22, R.color.ink).apply {
                        includeFontPadding = false
                        selectable()
                        setPadding(0, dp(10), if (c < columns - 1) gap else 0, dp(10))
                        line.addView(this)
                    }
                    if (view.typeface !== face) view.typeface = face
                    if (view.textSize != size) view.setTextSize(TypedValue.COMPLEX_UNIT_PX, size)
                    if (view.tag !== cell) { view.tag = cell; view.setLineSpacing(0f, 1f); view.text = cell.text }
                    val name = rows[0][c].text
                    view.contentDescription = if (r > 0 && c > 0 && name.isNotEmpty()) "$name: ${cell.text}" else null
                    val width = (widths[c] * size).toInt() + 2 + view.paddingRight
                    if (view.maxWidth != width) view.width = width
                }
            }
        }

        private fun showList() {
            val names = rows[0].map { it.text.replace('\n', ' ').removeSuffix(":") }
            val list = rows.drop(1).ifEmpty { listOf(listOf(Styled(names.joinToString(", ")))) } // nothing but the names so far
            list.forEachIndexed { r, row ->
                val view = getChildAt(r) as TextView? ?: context.words(17, 26, R.color.ink).apply {
                    includeFontPadding = false
                    setLineSpacing(0f, 1f)
                    selectable()
                    setPadding(0, dp(if (r == 0) 0 else 12), 0, dp(12))
                    addView(this)
                }
                if (view.tag == row) return@forEachIndexed
                view.tag = row
                view.text = SpannableStringBuilder().apply {
                    row.forEachIndexed { c, cell ->
                        if (cell.text.isEmpty()) return@forEachIndexed
                        if (isNotEmpty()) append('\n')
                        val from = length
                        if (c > 0 && names[c].isNotEmpty()) append("${names[c]}: ", ForegroundColorSpan(dim), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                        append(styled(cell))
                        if (c == 0) setSpan(context.bold(), from, length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                    }
                    lines(view.textSize * 26 / 17)
                }
            }
        }
    }

    private companion object {
        val WORD = Regex("""\S+?(?:(?<=\p{L})-(?=\p{L})|(?=\s|$))""") // a line may end behind a hyphen
        val LINE = Regex("""(?m)^([ \t]*)\S.*$""")
        val CODE_WIDTHS = listOf(80, 70)
        val LANGUAGES = mapOf("js" to "JavaScript", "javascript" to "JavaScript", "ts" to "TypeScript", "typescript" to "TypeScript", "cpp" to "C++",
            "csharp" to "C#", "html" to "HTML", "css" to "CSS", "json" to "JSON", "sql" to "SQL", "xml" to "XML", "yaml" to "YAML", "php" to "PHP")
    }
}

/** The letters of a table: their width, their size, and how much of the room its longest words may fill. */
class Step(val width: Int, val size: Float, val share: Float)
val TABLE_STEPS = listOf(Step(90, 15f, .8f), Step(80, 15f, .8f), Step(70, 15f, .8f), Step(60, 15f, .8f), Step(50, 15f, 1f), Step(50, 13.5f, 1f))

/** The first step, not before [from], at which what the table [needs] fits. None fits: the number of steps. */
fun tableStep(from: Int, room: Float, needs: (Int) -> Float) =
    (from until TABLE_STEPS.size).find { needs(it) <= room * TABLE_STEPS[it].share } ?: TABLE_STEPS.size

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
private class Marker(val sign: String, val indent: Int, val width: Int, val face: Typeface) : LeadingMarginSpan {
    override fun getLeadingMargin(first: Boolean) = indent + width
    override fun drawLeadingMargin(c: Canvas, p: Paint, x: Int, dir: Int, top: Int, base: Int, bottom: Int, text: CharSequence, start: Int, end: Int, first: Boolean, l: Layout) {
        if (start != 0) return
        val before = p.typeface
        p.typeface = face
        c.drawText(sign, (x + dir * indent).toFloat(), base.toFloat(), p)
        p.typeface = before
    }
}

/** A box or a table made of signs, not code: it is only right if its lines stay whole. */
fun isDrawing(code: String) = DRAWING.containsMatchIn(code)
private val DRAWING = Regex("""[┌╭┏╔]|[+|] ?:?(---|===)|--[+|]""")

/** The comments in [code]: whole lines, blocks, and what stands behind code, but there nothing with quotes: it may be part of a text. */
fun comments(code: Code) = COMMENT.findAll(code.text).filter { !code.language.startsWith("py") || !it.value.trimStart().startsWith("//") }.map { it.range } // divides in Python
private val COMMENT = Regex("""(?m)^[ \t]*(?:/\*[\s\S]*?(?:\*/|\z)|<!--[\s\S]*?(?:-->|\z)|(?:#(?![\w\[({])|//|--[ \t]).*$)|(?<=\S)[ \t]+(?:#|//)[ \t][^"'`\n]*$""")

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

/** A button of nothing but its word, on the page or on the [cloth]. */
fun Context.plainButton(label: String, size: Int, cloth: Boolean = false, tap: (View) -> Unit) = Button(this, null, 0, android.R.style.Widget_DeviceDefault_Button_Borderless).apply {
    text = label
    isAllCaps = false
    letterSpacing = 0f
    typeface = face(90, 700, size)
    textSize = size.toFloat()
    setTextColor(context.getColor(if (cloth) R.color.on_cloth else R.color.ink))
    background = touch(12, cloth)
    steady()
    minWidth = dp(48); minimumWidth = dp(48); minHeight = dp(48); minimumHeight = dp(48)
    setPadding(dp(12), 0, dp(12), 0)
    setOnClickListener(tap)
}

fun Context.copyButton(what: String, text: () -> CharSequence) = plainButton("Copy", 14) {
    getSystemService(ClipboardManager::class.java).setPrimaryClip(ClipData.newPlainText("PocketTitan", text().toString()))
}.apply { contentDescription = what }
