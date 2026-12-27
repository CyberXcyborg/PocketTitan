package app.pockettitan

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.random.Random

private const val ROUNDS = 20_000

class MarkdownTest {
    private val answer = """
        The sky is **blue** because of *Rayleigh* scattering.
        It is `code`.

        ### 1. How it works
        *   **Short waves:** scattered most
            *   violet
        2.  Second point
            goes on

        ---
        | Name | **Speed** |
        |:---|---:|
        | A \| B | 5<br>6 |
        | C |

        ```python
        def f(a, b):

            return a * b
        ```
        ${'$'}${'$'}\text{Speed} = \frac{\text{Way}}{\text{Time}}${'$'}${'$'}
        > Said **once**
        > and again
    """.trimIndent()

    private fun marks(s: Styled) = s.ranges.sortedBy { it.from }.map { it.style to s.text.substring(it.from, it.to) }

    @Test fun readsEveryKindOfBlock() {
        val b = blocks(answer)
        assertEquals(listOf("Words", "Words", "Words", "Words", "Words", "Break", "Table", "Code", "Words", "Words"), b.map { it::class.simpleName })
        val first = b[0] as Words
        assertEquals("The sky is blue because of Rayleigh scattering.\nIt is code.", first.text.text)
        assertEquals(listOf(Style.BOLD to "blue", Style.ITALIC to "Rayleigh", Style.CODE to "code"), marks(first.text))
        assertEquals(listOf(Kind.HEADING, 3, "1. How it works"), (b[1] as Words).let { listOf(it.kind, it.level, it.text.text) })
        assertEquals(listOf("•", 0, "Short waves: scattered most"), (b[2] as Words).let { listOf(it.marker, it.level, it.text.text) })
        assertEquals(listOf("•", 1, "violet"), (b[3] as Words).let { listOf(it.marker, it.level, it.text.text) })
        assertEquals(listOf("2.", 0, "Second point\ngoes on"), (b[4] as Words).let { listOf(it.marker, it.level, it.text.text) })
        assertEquals(listOf(listOf("Name", "Speed"), listOf("A | B", "5\n6"), listOf("C", "")), (b[6] as Table).rows.map { r -> r.map { it.text } })
        assertEquals(Code(b[7].at, "python", "def f(a, b):\n\n    return a * b"), b[7])
        assertEquals(listOf(Kind.FORMULA, "Speed = Way/Time"), (b[8] as Words).let { listOf(it.kind, it.text.text) })
        assertEquals(listOf(Kind.QUOTE, "Said once\nand again"), (b[9] as Words).let { listOf(it.kind, it.text.text) })
    }

    /** Written letter by letter and read again from the last block only, it must end up the same. */
    @Test fun growingAnswerEndsUpTheSame() {
        for (step in listOf(1, 2, 3, 7, 20)) {
            val done = ArrayList<Block>()
            var from = 0
            for (n in step..answer.length + step step step) {
                val whole = n >= answer.length
                val now = blocks(answer.take(n), from, open = !whole)
                if (now.isEmpty()) continue
                done.removeAll { it.at >= from }
                done += now
                from = now.last().at
            }
            assertEquals("step $step", blocks(answer), done)
        }
    }

    /** Whatever the model writes, reading it must not fail and must not lose text. */
    @Test fun survivesAnything() {
        val random = Random(1)
        val bits = listOf("*", "**", "_", "`", "```", "#", "## ", "|", "|---|", "-", "- ", "---", "1. ", "\n", "\n\n", " ", "    ", "$", "$$", "\\", "\\(", "\\)", "\\frac", "\\text",
            "{", "}", "^", "[", "](", ")", ">", "> ", "~~", "<br>", "a", "b", "1", "€", "😀", "x y")
        repeat(ROUNDS) {
            val s = (1..random.nextInt(1, 16)).joinToString("") { bits.random(random) }
            try {
                val whole = blocks(s)
                blocks(s, open = true)
                plain(s)
                var from = 0
                for (n in 1..s.length) blocks(s.take(n), from, open = true).lastOrNull()?.let { from = it.at }
                // Only the language of a code block and table cells without a column are left out
                if (whole.none { it is Code || it is Table }) assertEquals("€ signs", s.count { it == '€' }, plain(s).count { it == '€' })
            } catch (e: Throwable) {
                throw AssertionError("with " + s.replace("\n", "⏎"), e)
            }
        }
    }

    @Test fun halfWrittenMarksDoNotShow() {
        fun shown(s: String) = blocks(s, open = true).joinToString("/") { b ->
            when (b) { is Words -> b.text.text; is Code -> "[${b.text}]"; is Table -> "table${b.rows.size}"; is Break -> "break" }
        }
        assertEquals("", shown("##"))
        assertEquals("", shown("``"))
        assertEquals("", shown("| a | b |"))
        assertEquals("table1", shown("| a | b |\n|--"))
        assertEquals("table1", shown("| a | b |\n|---|---|\n"))
        assertEquals("so bold", shown("so **bold"))
        assertEquals("so bold", shown("so **bold*"))
        assertEquals("so ", shown("so **"))
        assertEquals("[x = 1]", shown("```\nx = 1\n``"))
        assertEquals(listOf(Style.BOLD to "bold"), marks((blocks("so **bold", open = true)[0] as Words).text))
    }

    @Test fun signsThatAreNoMarksStay() {
        for (s in listOf("5 * 3 * 2", "snake_case_name", "it costs $5 and $10", "a ** b", "2 < 3 | 4", "C# and F#", "*open", "100% ~ 5", "[1] and (2)"))
            assertEquals(s, inline(s).text)
        assertEquals("*not bold*", inline("""\*not bold\*""").text)
        assertEquals(listOf(Style.BOLD to "a b c", Style.ITALIC to "b"), marks(inline("**a *b* c**")))
        assertEquals(setOf(Style.BOLD to "x", Style.ITALIC to "x"), marks(inline("***x***")).toSet())
        assertEquals("see Site (https://a.b/c)", inline("see [Site](https://a.b/c)").text)
        assertEquals("36", (blocks("36")[0] as Words).text.text)
        assertTrue(blocks("\n\n").isEmpty())
    }

    @Test fun formulasBecomePlainLetters() {
        for ((tex, text) in mapOf(
            "E = mc^2" to "E = mc²", "\\lambda^{-4}" to "λ⁻⁴", "\\frac{a+b}{2}" to "(a+b)/2", "\\sqrt{x}" to "√x", "x_{n+1}" to "xₙ₊₁",
            "\\approx 450\\text{ nm}" to "≈ 450 nm", "90^\\circ" to "90°", "e^{kx}" to "e^(kx)", "a \\times b" to "a × b", "\\sin \\theta" to "sin θ",
            "H_2O" to "H₂O", "\\left( x \\right)" to "( x )", "50\\%" to "50%", "\\frac{1}{" to "1/")) assertEquals(tex, text, formula(tex))
        assertEquals("so x² is big", inline("so \$x^2\$ is big").text)
    }

    @Test fun clipboardTextHasNoMarks() =
        assertEquals("Hi there\n\n• a\n\n1. b\n\nx\ty\n1\t2", plain("**Hi** there\n* a\n1. b\n\n|x|y|\n|-|-|\n|1|2|"))
}
