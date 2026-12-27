package app.pockettitan

/** One part of an answer that gets a view of its own. [at] is where it starts in the source. */
sealed interface Block { val at: Int }

enum class Kind { TEXT, HEADING, ITEM, QUOTE, FORMULA }

/** [level]: 1 to 6 for a heading, how far to the right for the rest. [marker]: what stands before a list item. */
data class Words(override val at: Int, val kind: Kind, val text: Styled, val level: Int = 0, val marker: String = "") : Block
data class Code(override val at: Int, val language: String, val text: String) : Block
data class Table(override val at: Int, val rows: List<List<Styled>>) : Block
/** A line between two sections. */
data class Break(override val at: Int) : Block

enum class Style { BOLD, ITALIC, STRIKE, CODE }
data class Range(val style: Style, val from: Int, val to: Int)
data class Styled(val text: String, val ranges: List<Range> = emptyList())

private val FENCE = Regex("""^(`{3,}|~{3,})\s*([^\s`]*)[^`]*$""")
private val HEADING = Regex("""^(#{1,6})\s+(.*?)\s*#*$""")
private val ITEM = Regex("""^([-*+•]|\d{1,3}[.)])\s+(.*)$""")
private val BREAK = Regex("""^([-*_])( ?\1){2,}$""")
private val DIVIDER = Regex("""^\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?$""")
/** A last line that may still turn into something else. */
private val UNCLEAR = Regex("""^([-+*_#`~$|\\]{1,6}|\d{1,3}[.)]?)$""")
private val LINK = Regex("""\[([^]\n]+)]\((\S+?)\)""")
private val LINE_BREAK = Regex("""<br\s*/?>""")

/**
 * The parts of Markdown that this model writes, from position [from] on, which must be the start of a block.
 * Every block but the last is final, so while an answer is being written it is enough to read again from the last one.
 * [open]: the source is still being written. Half a mark at its end is left out, and bold text without an end is bold.
 */
fun blocks(source: CharSequence, from: Int = 0, open: Boolean = false): List<Block> {
    val out = ArrayList<Block>()
    fun end(at: Int) = source.indexOf('\n', at).let { if (it < 0) source.length else it }
    fun line(at: Int) = source.substring(at, end(at)).trim()
    fun divided(at: Int) = '|' in line(at) && end(at) < source.length && line(end(at) + 1).let { '-' in it && '|' in it && DIVIDER.matches(it) }
    fun plain(at: Int) = line(at).let { it.isNotEmpty() && listOf(FENCE, HEADING, ITEM, BREAK).none { r -> r.matches(it) } &&
        !it.startsWith(">") && !it.startsWith("$$") && !it.startsWith("\\[") && !divided(at) }

    var i = from
    while (i < source.length) {
        val at = i
        val line = line(at)
        val indent = source.substring(at, end(at)).takeWhile { it == ' ' || it == '\t' }.let { it.length + 3 * it.count { c -> c == '\t' } }
        val level = (indent + 2) / 4
        val last = end(at) == source.length
        i = end(at) + 1
        /** This line and those after it that belong to the same text. */
        fun text(first: String): Styled {
            val lines = arrayListOf(first)
            while (i < source.length && plain(i) && !(open && end(i) == source.length && UNCLEAR.matches(line(i)))) { lines += line(i); i = end(i) + 1 }
            return inline(lines.joinToString("\n"), open && i >= source.length)
        }
        if (line.isEmpty()) continue
        if (open && (last && UNCLEAR.matches(line) || line.startsWith("|") && (last || end(i) == source.length) && !divided(at))) break
        val fence = FENCE.find(line)
        val heading = HEADING.find(line)
        val item = ITEM.find(line)
        when {
            fence != null -> {
                val (mark, language) = fence.destructured
                val lines = ArrayList<String>()
                while (i < source.length) {
                    val next = source.substring(i, end(i))
                    val closed = next.trim().startsWith(mark) && next.trim().all { it == mark[0] }
                    val half = open && end(i) == source.length && next.isNotBlank() && next.trim().all { it == mark[0] }
                    i = end(i) + 1
                    if (closed || half) break
                    lines += if (next.take(indent).isBlank()) next.drop(indent) else next.trimStart()
                }
                out += Code(at, language, lines.joinToString("\n").trimEnd())
            }
            heading != null -> out += Words(at, Kind.HEADING, inline(heading.groupValues[2], open && last), heading.groupValues[1].length)
            BREAK.matches(line) -> out += Break(at)
            item != null -> {
                val (mark, first) = item.destructured
                out += Words(at, Kind.ITEM, text(first), level, if (mark[0].isDigit()) mark else "•")
            }
            line.startsWith(">") -> {
                val lines = arrayListOf(line.drop(1).trim())
                while (i < source.length && line(i).startsWith(">")) { lines += line(i).drop(1).trim(); i = end(i) + 1 }
                out += Words(at, Kind.QUOTE, inline(lines.joinToString("\n"), open && i >= source.length), level)
            }
            line.startsWith("$$") || line.startsWith("\\[") -> {
                val close = if (line.startsWith("$$")) "$$" else "\\]"
                val start = source.indexOf(line.take(2), at) + 2
                val stop = source.indexOf(close, start).let { if (it < 0) source.length else it }
                i = minOf(stop + 2, source.length)
                out += Words(at, Kind.FORMULA, Styled(formula(source.substring(start, stop))), level)
            }
            divided(at) -> {
                val rows = arrayListOf(cells(line))
                i = end(i) + 1
                while (i < source.length && '|' in line(i)) { rows += cells(line(i)); i = end(i) + 1 }
                val width = rows[0].size
                out += Table(at, rows.mapIndexed { n, row ->
                    List(width) { c -> inline(row.getOrElse(c) { "" }, open && i >= source.length && n == rows.lastIndex) }
                })
            }
            else -> out += Words(at, Kind.TEXT, text(line), level)
        }
    }
    return out
}

private fun cells(line: String): List<String> {
    val out = arrayListOf(StringBuilder())
    var code = false
    line.removePrefix("|").forEachIndexed { i, c ->
        if (c == '`') code = !code
        if (c == '|' && !code && line.removePrefix("|").getOrNull(i - 1) != '\\') out += StringBuilder() else out.last().append(c)
    }
    if (out.size > 1 && out.last().isBlank()) out.removeAt(out.lastIndex)
    return out.map { it.toString().replace("\\|", "|").trim() }
}

/** Bold, italic, code and formulas within a text. */
fun inline(source: String, open: Boolean = false): Styled {
    val s = source.replace(LINE_BREAK, "\n")
    class Mark(val sign: String, val at: Int)
    val out = StringBuilder()
    val ranges = ArrayList<Range>()
    val marks = ArrayList<Mark>()
    fun style(sign: String, from: Int) {
        if (from == out.length) return
        if (sign == "~~") ranges += Range(Style.STRIKE, from, out.length)
        if (sign[0] != '~' && sign.length != 2) ranges += Range(Style.ITALIC, from, out.length)
        if (sign[0] != '~' && sign.length > 1) ranges += Range(Style.BOLD, from, out.length)
    }
    /** Adds what is between [start] and the next [close] and returns the place behind it, or 0 if there is none. */
    fun until(close: String, start: Int, add: (String) -> Unit): Int {
        val end = s.indexOf(close, start)
        if (end < 0 && !open) return 0
        add(s.substring(start, if (end < 0) s.length else end))
        return if (end < 0) s.length else end + close.length
    }
    var i = 0
    while (i < s.length) {
        val c = s[i]
        val next = s.getOrNull(i + 1)
        var after = 0 // set when this place is more than one plain letter
        when {
            c == '\\' && (next == '(' || next == '[') -> after = until(if (next == '(') "\\)" else "\\]", i + 2) { out.append(formula(it)) }
            c == '\\' && next != null && !next.isLetterOrDigit() && !next.isWhitespace() -> { out.append(next); after = i + 2 }
            c == '`' -> {
                val sign = s.drop(i).takeWhile { it == '`' }
                after = until(sign, i + sign.length) {
                    val from = out.length
                    out.append(it.trim())
                    if (out.length > from) ranges += Range(Style.CODE, from, out.length)
                }
            }
            c == '$' && next == '$' -> after = until("$$", i + 2) { out.append(formula(it)) }
            c == '$' && next != null && !next.isWhitespace() -> { // but not the prices in "$5 and $10"
                var end = s.indexOf('$', i + 1)
                while (end > 0 && (s[end - 1].isWhitespace() || s.getOrNull(end + 1)?.isDigit() == true)) end = s.indexOf('$', end + 1)
                if (end > 0) { out.append(formula(s.substring(i + 1, end))); after = end + 1 }
            }
            c == '[' -> LINK.matchAt(s, i)?.let {
                val (name, link) = it.destructured
                out.append(if (name == link) name else "$name ($link)")
                after = i + it.value.length
            }
            c == '*' || c == '_' || c == '~' && next == '~' -> {
                var left = s.drop(i).takeWhile { it == c }.length
                val before = s.getOrNull(i - 1)
                val behind = s.getOrNull(i + left)
                after = i + left
                if (before != null && !before.isWhitespace() && (c != '_' || behind == null || !behind.isLetterOrDigit()))
                    while (left > 0 && marks.isNotEmpty() && marks.last().sign[0] == c && marks.last().sign.length <= left) {
                        val mark = marks.removeAt(marks.lastIndex)
                        style(mark.sign, mark.at)
                        left -= mark.sign.length
                    }
                val sign = c.toString().repeat(left)
                val starts = behind != null && !behind.isWhitespace() && (c != '_' || before == null || !before.isLetterOrDigit())
                if (left in 1..3 && starts) marks += Mark(sign, out.length)
                else if (left > 0 && !(open && behind == null)) out.append(sign) // at the very end it may still become a mark
            }
        }
        if (after == 0) { out.append(c); after = i + 1 }
        i = after
    }
    for (mark in marks.reversed()) if (open) style(mark.sign, mark.at) else { // it was no mark but a plain sign
        val n = mark.sign.length
        out.insert(mark.at, mark.sign)
        ranges.replaceAll { if (it.from >= mark.at) it.copy(from = it.from + n, to = it.to + n) else if (it.to > mark.at) it.copy(to = it.to + n) else it }
    }
    return Styled(out.toString(), ranges)
}

private val SIGNS = ("times × cdot · div ÷ pm ± mp ∓ ast ∗ approx ≈ sim ~ equiv ≡ cong ≅ propto ∝ ne ≠ neq ≠ le ≤ leq ≤ ge ≥ geq ≥ ll ≪ gg ≫ " +
    "to → rightarrow → longrightarrow → Rightarrow ⇒ implies ⇒ leftarrow ← Leftarrow ⇐ leftrightarrow ↔ Leftrightarrow ⇔ iff ⇔ uparrow ↑ downarrow ↓ " +
    "infty ∞ sum ∑ prod ∏ int ∫ partial ∂ nabla ∇ degree ° circ ° prime ′ ldots … dots … cdots ⋯ in ∈ notin ∉ forall ∀ exists ∃ neg ¬ land ∧ lor ∨ " +
    "cup ∪ cap ∩ subset ⊂ subseteq ⊆ emptyset ∅ angle ∠ perp ⊥ parallel ∥ mid | hbar ħ ell ℓ lfloor ⌊ rfloor ⌋ lceil ⌈ rceil ⌉ langle ⟨ rangle ⟩ " +
    "alpha α beta β gamma γ delta δ epsilon ε varepsilon ε zeta ζ eta η theta θ iota ι kappa κ lambda λ mu μ nu ν xi ξ pi π rho ρ sigma σ tau τ " +
    "upsilon υ phi φ varphi φ chi χ psi ψ omega ω Gamma Γ Delta Δ Theta Θ Lambda Λ Xi Ξ Pi Π Sigma Σ Phi Φ Psi Ψ Omega Ω " +
    "left  right  big  Big  bigg  Bigg  displaystyle  limits ").split(' ').chunked(2).filter { it.size == 2 }.associate { (name, sign) -> name to sign }
private const val HIGH = "0⁰1¹2²3³4⁴5⁵6⁶7⁷8⁸9⁹+⁺-⁻−⁻=⁼(⁽)⁾nⁿiⁱ°°′′"
private const val LOW = "0₀1₁2₂3₃4₄5₅6₆7₇8₈9₉+₊-₋−₋=₌(₍)₎aₐeₑoₒxₓnₙiᵢ"

/** A LaTeX formula in plain letters: \frac{a}{b} becomes a/b and x^2 becomes x². */
fun formula(tex: String): String {
    var i = 0
    lateinit var piece: () -> String
    fun until(end: Char?): String {
        val out = StringBuilder()
        while (i < tex.length && tex[i] != end) out.append(piece())
        i++
        return out.toString()
    }
    fun argument(): String { while (tex.getOrNull(i) == ' ') i++; return if (i < tex.length) piece() else "" }
    fun group(s: String) = if (s.trim().none { it in " +-−/·×÷=" }) s.trim() else "(${s.trim()})"
    fun script(sign: Char, s: String): String {
        val table = if (sign == '^') HIGH else LOW
        if (s.isNotEmpty() && s.all { c -> table.indices.any { it % 2 == 0 && table[it] == c } })
            return s.map { c -> table[table.indices.first { it % 2 == 0 && table[it] == c } + 1] }.joinToString("")
        return if (s.length == 1) "$sign$s" else "$sign($s)"
    }
    piece = {
        when (val c = tex[i++]) {
            '{' -> until('}')
            '^', '_' -> script(c, argument())
            '&' -> ""
            '~' -> " "
            '\\' -> {
                val name = tex.drop(i).takeWhile { it.isLetter() }
                i += name.length
                when (name) {
                    "" -> when (val sign = tex.getOrNull(i++)) { null, '!' -> ""; '\\' -> "\n"; ',', ';', ':' -> " "; else -> sign.toString() }
                    "frac", "dfrac", "tfrac" -> { val a = argument(); val b = argument(); "${group(a)}/${group(b)}" }
                    "sqrt" -> "√" + group(argument())
                    "quad", "qquad" -> "  "
                    "begin", "end" -> { argument(); "" }
                    "text", "textbf", "textit", "mathrm", "mathbf", "mathit", "mathbb", "mathcal", "operatorname", "boxed", "vec", "bar", "hat", "overline", "underline" -> argument()
                    else -> SIGNS[name] ?: name // sin, log, max
                }
            }
            else -> c.toString()
        }
    }
    return until(null).replace(Regex(" {2,}"), " ").trim()
}

/** What the reader sees, without the marks: for the clipboard. */
fun plain(source: CharSequence): String = blocks(source).joinToString("\n\n") { b ->
    when (b) {
        is Words -> (if (b.kind == Kind.ITEM) "    ".repeat(b.level) + b.marker + " " else "") + b.text.text
        is Code -> b.text
        is Table -> b.rows.joinToString("\n") { row -> row.joinToString("\t") { it.text.replace('\n', ' ') } }
        is Break -> ""
    }
}.replace(Regex("\n{3,}"), "\n\n").trim()
