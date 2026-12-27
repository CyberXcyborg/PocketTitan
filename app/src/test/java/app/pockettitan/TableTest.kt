package app.pockettitan

import org.junit.Assert.assertArrayEquals
import org.junit.Test

class TableTest {
    private fun check(least: List<Float>, want: List<Float>, room: Float, vararg widths: Float) =
        assertArrayEquals(widths, columnWidths(least, want, room).toFloatArray(), .01f)

    @Test fun shortColumnsGetAllAndLongOnesShareTheRest() = check(listOf(5f, 8f, 7f), listOf(8f, 40f, 60f), 40f, 8f, 16f, 16f)
    @Test fun aSmallTableStaysSmall() = check(listOf(3f, 4f), listOf(6f, 9f), 40f, 6f, 9f)
    @Test fun noColumnGetsLessThanItNeeds() = check(listOf(5f, 20f, 5f), listOf(30f, 30f, 30f), 36f, 8f, 20f, 8f)
    @Test fun isWiderThanTheRoomOnlyIfItMust() = check(listOf(20f, 20f), listOf(50f, 50f), 30f, 20f, 20f)
}
