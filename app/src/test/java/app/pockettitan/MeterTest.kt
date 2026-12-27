package app.pockettitan

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class MeterTest {
    private val pass = 60_000_000L // ns

    @Test fun showsTheRightSpeedFromTheStartAndFollowsChanges() {
        val meter = Meter()
        var now = 1L
        var tokens = 1
        assertEquals("Answering", meter.add(tokens, now))
        fun run(perPass: Int, passes: Int) = (1..passes).mapNotNull { now += pass; tokens += perPass; meter.add(tokens, now)?.let { s -> now to s } }
        val fast = run(3, 50) // 3 tokens in 60 ms are 50 per second
        assertTrue(fast.isNotEmpty() && fast.all { it.second == "50 tokens per second" })
        assertTrue(fast.zipWithNext().all { (a, b) -> b.first - a.first >= 500_000_000 })
        assertEquals(50 / 60f, meter.heat, .03f)
        assertEquals("17 tokens per second", run(1, 100).last().second)
    }

    @Test fun saysAnsweringWhenNobodyCounts() {
        val meter = Meter()
        assertEquals(listOf("Answering", null, null), List(3) { meter.add(0, 5L + it) })
    }
}
