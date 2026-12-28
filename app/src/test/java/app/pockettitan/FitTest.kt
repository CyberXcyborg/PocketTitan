package app.pockettitan

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class FitTest {
    /** How wide the letters of serif.ttf are with 50, 100 and 150, weight 800, in thousandths of their size. _ is the space. */
    private val font = ("_189,242,291 ?478,586,694 D623,812,953 H645,821,978 N595,748,878 P573,705,829 T567,725,865 W812,1022,1195 a498,602,717 " +
        "b542,678,807 c475,579,686 d541,675,803 e489,600,711 f351,432,512 g524,637,756 h550,674,810 i276,336,398 k563,703,833 " +
        "l275,335,397 m801,981,1181 n551,679,813 o527,656,777 p545,680,811 r386,470,561 s437,530,635 t344,414,493 u543,668,799 " +
        "v483,592,699 w692,857,1005 y487,604,705 З530,660,790 а498,602,717 б532,661,790 г429,517,615 д520,637,716 е489,600,711 " +
        "з475,555,670 и561,691,823 к562,703,832 м662,801,949 н554,682,813 о527,656,777 р545,680,811 с475,579,686 т521,604,720 " +
        "у487,604,705 ш808,987,1175 ј274,322,383 њ789,950,1127")
        .split(' ').associate { it[0] to it.drop(1).split(',').map { n -> n.toFloat() / 1000 } }

    private fun measure(text: String, width: Int) = text.sumOf { c ->
        val (a, b, d) = font.getValue(if (c == ' ') '_' else c)
        (if (width < 100) a + (b - a) * (width - 50) / 50 else b + (d - b) * (width - 100) / 50).toDouble()
    }.toFloat()

    private fun fit(text: String, top: Float = 72f, budget: Float = 150f) = fitted(text, 371f, top, budget, 24f, ::measure)

    private fun check(split: String, top: Float = 72f, budget: Float = 150f) {
        val lines = fit(split.replace(" | ", " "), top, budget)
        assertEquals(split, lines.joinToString(" | ") { it.text })
        for (line in lines) assertEquals(371f, line.size * measure(line.text, line.width), .1f)
    }

    @Test fun firstScreen() = check("Nothing | you write | can leave this | phone", 104f, 300f)
    @Test fun threeLines() = check("Why does titanium | change color when | it gets hot?")
    @Test fun code() = check("Write a Python | function that checks | a password")
    @Test fun twoLines() = check("Plan three dinners with | eggs and rice")
    @Test fun problem() = check("The model file | is missing")
    @Test fun longWord() = check("Was bedeutet | Donaudampfschifffahrtsgesellschaft?")
    @Test fun cyrillic() = check("Зашто титан | мења боју кад се загреје?")

    @Test fun aPhoneOnItsSideHasRoomForOneLine() {
        for (text in listOf("Why does titanium change color when it gets hot?", "Plan three dinners with eggs and rice", "The model file is missing"))
            assertEquals(text, fitted(text, 640f, 56f, 74f, 24f, ::measure).single().text)
    }

    @Test fun shortTextStaysAtTheTopSize() = assertEquals(listOf(Line("Hi", 72f, 150)), fit(" Hi "))

    @Test fun aWordThatIsTooLongGetsSmaller() {
        val line = fit("Donaudampfschifffahrtsgesellschaft".repeat(2)).single()
        assertTrue(line.size < 24)
        assertEquals(50, line.width)
        assertEquals(371f, line.size * measure(line.text, 50), .1f)
    }
}
