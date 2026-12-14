# Questions and answers

These are the questions I kept asking myself while doing this project, plus the ones asked after presenting this project. The answers are short, with links to files its numbers come from.

## 1. What am I forecasting, and why call it a weather-like forecast?

A bus counts as bunched when it arrives less than two minutes behind the bus ahead of it, at the
same stop and in the same direction. At ten stops along 79th Street, I gave the chance of that
happening 5, 10, 20 and 40 minutes ahead, the way a weather forecast gives a chance of rain.

Bunching matters because riders wait longer. At Halsted on weekday afternoons, the eastbound wait
averaged 4.3 minutes as the buses actually ran. The same buses spaced evenly would have meant
2.4 minutes.

In class, a weather-like forecast is one whose lead time is much shorter than the life of the
model, so it can be tested on many fresh cases and its mistakes can teach you something (Lecture 2;
Smith, "What might we learn from climate forecasts?", PNAS, 2002). A bus forecast gets thousands of
new cases a week, so it fits that definition.

Numbers: results/wait_time_halsted_restored.csv.

## 2. Why route 79?

It's one of CTA's busiest and most frequent bus routes. It runs 11.6 miles straight across the
South Side, from Ford City to the lake. It crosses about a dozen north-south bus routes and meets
the Red Line. Since March 2025 it has been on CTA's Frequent Network, which promises a bus every
10 minutes or better from 6 am to 9 pm.

It also isn't unusual. Comparing 118 CTA routes, bunching tracks a route's length and how often
its buses come, and route 79 sits in the middle of the pack for both. My logger was set up around
its stops from the start.

Numbers: results/route_shape_fit.csv.

## 3. Why two minutes, and does that choice matter?

Two minutes is well under half of the five-minute gap the timetable promises at rush hour, so a
pair that close is clearly not running as scheduled. CTA's own bunching measure uses 60 seconds.

The choice changes the numbers but not the story. Using 1.5 or 2.5 minutes moved the five-minute
skill from about 12% to between 9.5% and 14.5%. At every threshold, the 40-minute forecast was
no better than the usual rate.

Numbers: results/test_threshold.csv.

## 4. How often do riders wait more than 10 minutes?

On weekdays from 6 am to 8 pm, during the five test weeks, one gap in four between buses was longer
than 10 minutes. Long gaps cover more of the clock, so about half of riders who show up at a random
moment land in one. About 15% of riders waited more than 10 minutes.

At Halsted from 3 to 7 pm, where buses are scheduled every five minutes, the numbers were better: 16% of gaps, 40% of riders
landing in one, and 11% waiting more than 10 minutes.

Numbers: results/qa_numbers.md.

## 5. Where does the data come from, and how good is it?

Two sources. Volunteers at Chi Hack Night started saving every CTA bus's position every five
minutes in 2022 for their Ghost Buses project, and the University of Chicago's Mansueto Institute
now keeps that archive. I used October to mid-December of 2024 and 2025, and September to October
2026. From October 24 to December 9, 2026, I also ran my own logger every 30 seconds, which saved
CTA's own arrival predictions too.

For the same buses at the same stops, the archive's arrival times landed a median of 24 seconds from
my logger's. About one forecast in ten has no outcome. Most of those were buses my own processing
dropped in the turnaround loop near the lake, not buses CTA pulled from service. Putting them back
raises the share of bunched arrivals from 15.5% to 16.3%.

Numbers: results/ops_missing_summary.csv, results/ops_restored_outcomes.csv.

## 6. How does the forecast work?

It looks for the past. I describe the current moment with 15 numbers, such as where the bus is, how
far the buses ahead and behind are, the last few gaps, and the time of day. Then I find the 100
moments in the archive that looked most like it and count how many ended bunched.

That count gets mixed with the usual rate, meaning how often buses bunched at that stop, hour and type of
day over the previous four weeks. The usual rate counts as 50 extra cases. If 40 of the 100 look-alikes
bunched and the usual rate is 15%, the forecast is (40 + 7.5) / 150, or about 32%.

Numbers: results/analogs_grid.csv (the 60 settings I tried before choosing).

## 7. How far ahead does it work?

Compared with the usual rate, the forecast improved the score by 13% at 5 minutes, 7% at 10, 3% at
20 and under 1% at 40. The skill roughly halves each time the lead doubles. A pair that had already
formed was no harder to forecast, and if anything a little easier.

The skill fades because ordinary delays, like a long light or a crowded stop, pile up faster along
the route than bunching feeds on itself. In my simulator, the random delays over a trip were about
ten times larger than the push that closes a gap.

My professor asked twice what a 40-minute forecast is for. Mostly for knowing where to stop: by 40
minutes, the usual rate is as good as this information gets, so nobody should act on a 40-minute
forecast from this model.

Numbers: results/live_scores.csv, results/key_numbers.md.

## 8. Was the test fair?

I fixed the model and the scoring rules on November 2 and pushed that version to GitHub before the
test weeks began. Then I logged five weeks, November 3 to December 7. On December 8, I replayed those
weeks, giving the frozen model only what it would have known at each moment. So the forecasts are
replayed, not issued live, but nothing was changed after seeing the outcomes.

This repository reproduces the frozen model's tuning forecasts exactly. Anything I tried after the
freeze is labeled that way.

Numbers: results/frozen_check.json.

## 9. How does it compare with CTA's own predictions?

CTA's app predicts when each bus will arrive, not whether two will arrive together. To compare, I
took CTA's predicted gap between two buses and checked how often similar predictions had come true
over a few days. That turned each prediction into a chance of bunching.

Five minutes out, CTA's predictions looked better than mine at first. But CTA was working from bus
positions a few seconds old, while my model used snapshots about two minutes old. When I gave both
the same moment, my forecast did slightly better: 13% better than the usual rate, against 11.5% for
CTA. Ten and twenty minutes out, mine was clearly better.

My conversion was also hard on CTA: it never let CTA's chance of bunching fall below 2.5%, which hurt
CTA most at the longer leads.

Numbers: results/tables/table_cta.tex, results/cta_same_time.csv.

## 10. What about weekends and Thanksgiving?

Weekends are in the forecasts. The test weeks had 26 weekdays, 5 Saturdays and 5 Sundays. About 16%
of weekday arrivals bunched, 18% on Saturdays and 10% on Sundays, though five days each is too few
to say much. The pictures and the wait example focus on weekday afternoons because that's when the
most people ride and the timetable promises the most buses.

Thanksgiving was different. CTA ran its Sunday schedule that day, but my models sorted days only by
day of the week, so they treated it as a normal Thursday. Only 8% of arrivals bunched. I had
collected holiday calendars but no model used them. That's the first fix I'd make. It also flattered
my forecast: the usual rate expected weekday bunching all that week, so beating it was easier.

Numbers: results/qa_numbers.md.

## 11. What about express buses?

Route 79 has none. It's local only. CTA runs express buses on other corridors, such as the X4
Cottage Grove, X9 Ashland, X49 Western, J14 Jeffery Jump and the Lake Shore expresses.

Route 79 has something close: short trips. Some westbound trips end at Western Avenue, and some
eastbound trips end at the 79th Red Line station. A rider going past those points can't use those
buses, so their real wait is longer than the gaps I measured. The timetable itself puts 6 of 54
afternoon gaps at Halsted under two minutes, and every one involves a short trip to the Red Line.

Dispatchers elsewhere sometimes have a bunched bus skip stops to pull a pair apart. I don't know
whether CTA does that on 79.

## 12. Does bunching follow any patterns?

- A bad morning means a somewhat worse afternoon. Across 149 weekdays, the two lined up moderately
  (correlation 0.46). Afternoons after the worst mornings ran about 3 points above those after the
  best, out of about 21%.
- Particular buses don't. A bus that bunched more than usual for its times and stops over four weeks
  was no more likely to do so over the next four, or from one week to the next. It's the run, not
  the vehicle.
- Home games don't. On 102 Bears, Bulls, Blackhawks and White Sox home-game days, route 79 bunched
  no more than usual. The closest stadium is about five miles away.
- Fog does. When visibility at Midway dropped under 3 miles, bunching rose about 5 points. Rain and
  snow showed no clear effect.
- Buses get swapped. CTA's data says which scheduled block of work each bus is on. In a first look
  at 42 days, about a third of blocks were covered by more than one bus during the day. I haven't
  separated planned changeovers from buses pulled mid-route.

Numbers: results/qa_numbers.md, results/game_schedule.csv.

## 13. Did anything beat the frozen model, and could a forecast prevent bunching?

After the freeze, I tried two more models and labeled them as after-the-fact. One learns from the
same 15 numbers how much each one matters (gradient boosting). It beat the frozen model at every
lead. The other is a simulator that moves every tracked bus forward 200 times. It did best at 5 to
20 minutes, because it uses where every bus is instead of a summary.

I also used the simulator to test holding: keeping a bus at a stop for two minutes when the
10-minute forecast said more than 30%. The held bus's own chance of bunching fell from 42% to 36%,
and across all buses it prevented about one bunched arrival for every seven holds. Holding buses
without the forecast prevented none. But the held bus's riders were delayed, and this is the
simulator talking to itself. No real bus was held. Whether riders would come out ahead is still
open.

Numbers: results/boost_scores.csv, results/dwell_scores.csv, results/holding_summary.csv.
