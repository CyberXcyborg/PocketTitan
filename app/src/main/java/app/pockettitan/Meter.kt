package app.pockettitan

import kotlin.math.exp
import kotlin.math.roundToInt

/** How fast an answer comes right now: an average in which the last second counts most. */
class Meter {
    private var tokens = 0
    private var time = 0L
    private var shown = 0L
    private var sum = 0.0
    private var weight = 0.0

    /** In tokens per second, 0 as long as it is not known. */
    var speed = 0.0
        private set

    /** Takes the number of tokens so far. Returns what to show, but no wild guess from the first words, and nothing faster than people can read. */
    fun add(total: Int, now: Long = System.nanoTime()): String? {
        if (time == 0L) {
            tokens = total
            time = now
            shown = now
            return "Answering"
        }
        if (total == 0) return null // Google's engine does not count
        val seconds = maxOf(now - time, 1) / 1e9
        val old = exp(-seconds / .8)
        sum = sum * old + (total - tokens) / seconds * (1 - old)
        weight = weight * old + 1 - old
        speed = sum / weight
        tokens = total
        time = now
        if (now - shown < 500_000_000) return null
        shown = now
        return "${speed.roundToInt()} tokens per second"
    }
}

/** The letters that show a speed get wider with it: 50 when nothing comes, 150 at 120 tokens per second. In steps of 5, so that a font is used again. */
fun liveWidth(speed: Double) = ((50 + 100 * speed / 120).coerceIn(50.0, 150.0) / 5).roundToInt() * 5
