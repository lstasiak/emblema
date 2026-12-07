# ADR-0087: A lead read on a few units is held to the spread between the units as well as over the occasions they share

- Status: accepted (2026-12-06)
- Date: 2026-12-06
- Extends ADR-0032; departs from it in the interval's form and where the repeats' spread enters

## Context

The fleet's readings ask whether a forecaster leads a bar, the best of several classical
answers, on a turbine it never read. The registered interval draws the starts' dates again with
the turbines fixed: it says how the same turbines would read in other weeks, not how another
would.

The turbines held out are few: two and four on two farms of one maker, ten on a farm of
another. On validation one row read [0.837; 0.917] over starts while two of its eight
turbines read 0.46 and 0.54 and the other six 1.01 to 1.12
([forecaster-adaptation.md](../verification/forecaster-adaptation.md), 2026-11-28).

A simulation on the held-out layout, with validation's spreads, counted how often an interval
confirms a lead where none is planted, at a nominal 2.5 % (same note, 2026-12-06):

| Interval | Confirms a lead that is not there |
|---|---|
| over the starts' months alone | 5 % to 34 % |
| over the turbines alone | 1 % to 25 % |
| the one decided here | 0.1 % to 1.5 % |

The first is over its level everywhere, most where turbines differ; the second where a month's
weather dominates.

## Decision

- **A comparison's windows are cells of a unit on an occasion** (`CrossedUnits`): the turbine,
  and the calendar month of a start. A group of units is a farm, with its own bar.
- **The lead is the mean over the units of each unit's mean log ratio**, at the member of the
  bar where that mean over the group's units is largest, so no member is led less than the one
  read.
- **Three variances are added** (`CrossedUnitBootstrap`): over the occasions, drawn again whole,
  every group on one draw and the member chosen again in each; between the units, their variance
  over their number; and over repeats of the answer's fit, which ADR-0032 keeps out of an
  interval: here the reading states it from fits measured elsewhere.
- **The sum is read against Student's t** (`StudentT`) at one fewer degrees than
  the units or the occasions, whichever are fewer. By the units alone, three months on ten
  units nearly alike confirm a lead that is not there in 7 %.
- **The units of every group are read as one.** A gap between two farms' levels counts into the
  spread; two turbines are never asked for one of their own.
- **Rows are judged by declared rules** (`CrossedUnitRules`), on one-sided p-values against a
  bound. A row of several comparisons enters by its largest; the rows' leads are held under
  `HolmCorrection`. A gain is a second claim, on each comparison of a row whose lead stands: its
  p-value against the least gain is held to the level over the number of rows.
- **The interval over starts alone stays beside**, per farm.

## Consequences

- The interval is wider: on six turbines whose log ratios spread by 0.105 the upper edge lies
  1.18 times the point; over starts alone, validation rows read 1.02 to 1.07.
- A lead is still found: at a true ratio of 0.80 it is confirmed in 80 % of readings on six
  turbines and 98.5 % on ten; in a family of four, 39 % and 91 %.
- The least gain of 0.80 is hard to reach on six turbines: at a true 0.65 the family reaches it
  in 32 %, on ten in 85 %.
- A row whose turbines fall into two kinds cannot be decided on six (7 % at a true 0.80), and is
  declared descriptive.
- A unit's scatter on an occasion enters both the draws and the units' spread, which only widens
  the interval.
- The reading generalises to turbines like those read, not to another farm.

## Alternatives considered

- *The interval over starts alone*, or *Student's t over the turbines alone*: the table.
- *The spread taken within each farm*: leans on a spread of two turbines; with the farms weighed
  alike and turbines of two kinds it confirms a lead that is not there in 1.8 % at a level of
  0.5 %.
- *A mixed model with crossed random effects*: the textbook form; it needs a numerical fit and a
  small-sample correction the package lacks.
- *A numerical library for the t distribution*: a dependency of the core and every image for
  one function, against ADR-0074.

## Revisit when

A reading holds about ten units on every farm, fewer occasions than units, or a third axis of
dependence.
