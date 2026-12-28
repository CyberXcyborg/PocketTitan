package app.pockettitan

/** One way to run the model. TITAN is our own engine, the others are LiteRT-LM.
 *  MTP = the model's own drafter guesses tokens, the full model checks them. */
enum class Mode(val label: String, val gpu: Boolean, val mtp: Boolean) {
    TITAN("PocketTitan", true, true),
    GPU_MTP("Google, GPU, guessing ahead", true, true), GPU("Google, GPU", true, false),
    CPU_MTP("Google, CPU, guessing ahead", false, true), CPU("Google, CPU", false, false)
}

data class Speed(val tokens: Int, val firstTokenSec: Double, val decodeSec: Double) {
    val tokensPerSec get() = if (decodeSec > 0) tokens / decodeSec else 0.0
}

/** Total tokens over total time, so one short answer cannot dominate. */
fun total(runs: List<Speed>) =
    Speed(runs.sumOf { it.tokens }, runs.map { it.firstTokenSec }.average(), runs.sumOf { it.decodeSec })

/** What an engine reached in the speed test, and what it wrote in one second. */
class Result(val speed: Speed, val second: String)

/** The part of [text], [speed].tokens long, that came in one second: whole words, and at least one. */
fun oneSecond(text: String, speed: Speed): String {
    if (speed.tokens == 0) return ""
    val line = text.replace(Regex("""\s+"""), " ").trim()
    val end = (line.length * minOf(1.0, speed.tokensPerSec / speed.tokens)).toInt()
    if (end == line.length || line[end] == ' ') return line.take(end)
    val cut = line.lastIndexOf(' ', end)
    return if (cut > 0) line.take(cut) else line.substringBefore(' ')
}

/** Modes to try, fastest measured first. Failed modes (speed 0) are left out, unmeasured ones keep enum order at the end. */
fun loadOrder(measured: Map<Mode, Float>): List<Mode> =
    Mode.entries.filter { measured[it] != 0f }.sortedByDescending { measured[it] ?: -1f }
