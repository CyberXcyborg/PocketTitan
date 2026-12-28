package app.pockettitan

import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.roundToInt

/** One line of big letters: [size] in dp, and how wide the letters are made, 50 to 150. */
data class Line(val text: String, val size: Float, val width: Int)

private val SPACE = Regex("""\s+""")
private val SMALL = Regex("""\p{Ll}{1,3}""")
private const val LINES = 5
private const val CLOSE = .92f // from line to line, in sizes: about what is left when they are packed
private const val PAUSE = .5f // the gain if a line ends where the reader pauses

/**
 * Packs [text] into lines that are all as wide as the [room], with wider or narrower letters. Of all ways to split it, this
 * takes the one that fills the [budget] of height best with letters of nearly the same size. All lengths are in dp. No
 * letter gets larger than [top], and only a word that is too long makes one smaller than [least].
 * [measure] says how wide a text is at size 1 with letters of a width.
 */
fun fitted(text: String, room: Float, top: Float, budget: Float, least: Float, measure: (String, Int) -> Float): List<Line> {
    val words = text.trim().split(SPACE)
    val n = words.size
    // With letters of 50, 100 and 150: a space, and the first words together with a space behind each
    val spaces = FloatArray(3) { measure(" ", 50 + 50 * it) }
    val sums = Array(3) { k -> FloatArray(n + 1).also { for (i in 0 until n) it[i + 1] = it[i] + measure(words[i], 50 + 50 * k) + spaces[k] } }
    fun wide(k: Int, from: Int, to: Int) = sums[k][to] - sums[k][from] - spaces[k]
    // Of every possible line, words i until j at i * n + j - 1: the smallest and the largest size that fills the room, and what goes into the mean
    val low = FloatArray(n * n)
    val high = FloatArray(n * n)
    val mean = FloatArray(n * n)
    for (i in 0 until n) for (j in i + 1..n) {
        low[i * n + j - 1] = room / wide(2, i, j)
        high[i * n + j - 1] = minOf(top, room / wide(0, i, j))
        mean[i * n + j - 1] = ln(room / wide(1, i, j))
    }
    val end = FloatArray(n) { if (SMALL.matches(words[it])) 1f else if (words[it].last() in ",.:;!?") -PAUSE else 0f } // what a line costs that ends here

    val at = IntArray(LINES) // the lines, as places in those lists
    val chosen = IntArray(LINES)
    var count = 0
    var best = Float.MAX_VALUE
    fun size(line: Int, same: Float) = minOf(high[line], maxOf(low[line], same, least))
    fun cost(height: Float, large: Float, little: Float) = (if (height > budget) 10 + (height - budget) / 4 else 3 * (budget - height) / budget) +
        8 * maxOf(0f, large / little - 1.5f) + 24 * maxOf(0f, 1 - little / least)
    fun same(lines: IntArray, count: Int): Float { // the size that all lines get if they can
        var sum = 0f
        for (i in 0 until count) sum += mean[lines[i]]
        return exp(sum / count)
    }
    fun rate(lines: Int) {
        val same = same(at, lines)
        var height = 0f
        var large = 0f
        var little = Float.MAX_VALUE
        var sum = 0f
        for (i in 0 until lines) {
            val size = size(at[i], same)
            height += size * CLOSE
            large = maxOf(large, size)
            little = minOf(little, size)
            if (lines > 1 && size < low[at[i]] * .98f) sum += 6 // too short to fill the room
            if (i < lines - 1) sum += end[at[i] % n]
        }
        sum += cost(height, large, little)
        if (sum < best) { best = sum; count = lines; at.copyInto(chosen) }
    }
    /** Tries every end for the next line. [height], [large] and [little] are the least that the lines so far make of these. */
    fun split(line: Int, from: Int, height: Float, large: Float, little: Float) {
        for (to in n downTo from + 1) {
            val k = from * n + to - 1
            at[line] = k
            if (to == n) { rate(line + 1); continue }
            if (line == LINES - 1) return
            val size = minOf(top, low[k])
            val h = height + size * CLOSE
            val l = maxOf(large, size)
            val s = minOf(little, high[k])
            if (cost(maxOf(h, budget), l, s) - LINES * PAUSE < best) split(line + 1, to, h, l, s) // or it can only get worse
        }
    }
    split(0, 0, 0f, 0f, Float.MAX_VALUE)
    val same = same(chosen, count)
    return List(count) { i ->
        val from = chosen[i] / n
        val to = chosen[i] % n + 1
        val size = size(chosen[i], same)
        val width = (stretch(size * wide(0, from, to), size * wide(1, from, to), size * wide(2, from, to), room) / 5).roundToInt() * 5 // few widths, so that a font is used again
        val line = words.subList(from, to).joinToString(" ")
        Line(line, minOf(top, room / measure(line, width)), width)
    }
}

/**
 * How wide the letters must be to make a text as wide as [want], from its width with letters of 50, 100 and 150. Between
 * these a text grows in two straight lines.
 */
fun stretch(at50: Float, at100: Float, at150: Float, want: Float) = when {
    want <= at50 -> 50f
    want <= at100 -> 50 + 50 * (want - at50) / (at100 - at50)
    want <= at150 -> 100 + 50 * (want - at100) / (at150 - at100)
    else -> 150f
}
