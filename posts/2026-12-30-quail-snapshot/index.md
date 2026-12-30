---
title: Does Quail Snapshot Your Table When You GROUP BY an AI Answer?
date: "2026-12-30"
author: Vishal Bakshi
description: A viewer asked what happens inside a SQL query that groups by a model's answer. I ran the query again and recorded every file it made.
image: two-programs.png
filters:
   - lightbox
lightbox: auto
categories:
    - LLM
    - Quail
    - SQL
---

A viewer left a good question on [my video about AI functions in SQL](https://www.youtube.com/watch?v=No8AL5yg_vk) with [Quail](https://github.com/fsdatalab/quail):

> Cool video.. I'm more interested in how the query is performing that much faster. For example, for your first question first it needs to run every row of s.title to get things in text then group by based on that. Does it mean that it will create an intermediate snapshot of the table for performing aggregator functions?

I'm not familiar with Quail's internals, so I ran the query again with Claude's help and recorded every file it made. You can click through each step, with the real data, in the [interactive version](http://vishalbakshi.com/retrieval-evals/#youtube-shorts-evals/trace).

The short answer: I found no snapshot of the whole table, and none for the `GROUP BY`. Quail did make a few short-lived files to pass data to and from the model.

## The query

This is the first query from the video. For each of my YouTube Shorts, it asks a model: does the first line ask the viewer a question? Then it groups by the yes/no answer and averages how much of each Short people watched.

```sql
SELECT AI.IF(PROMPT('Does the first line of this transcript ask the viewer a question? {0}', s.transcript)) AS opens_with_question,
       COUNT(*) AS shorts,
       AVG(s.avg_pct_viewed) AS avg_pct_viewed,
       AVG(s.engaged_pct) AS engaged_pct
FROM shorts s
WHERE s.avg_pct_viewed IS NOT NULL
GROUP BY 1
```

I used Quail 0.2.0, the same version as in the video, with a smaller model (LFM2 2.6B) and a smaller GPU (L40S) to save money.

## The plan

Quail prints its plan before it runs. You read it from the bottom up.

Reading the SQL, I thought the AI call happened as part of the `GROUP BY`. The plan shows two separate steps: first the model answers for every row, then `GROUP BY` uses those answers.

![The plan, read from the bottom up](plan.png){width=60%}

## WHERE runs first

Before the model does anything, `WHERE` runs. 52 Shorts go in and 47 come out.

The 5 it drops have no watch data. The model never sees them, so no GPU time is spent on them.

![The 5 Shorts that WHERE drops](where.png){width=60%}

## Two programs

I didn't expect this part: the query uses two running programs on the same machine.

One runs the SQL. The other holds the model on the GPU. They can't see each other's memory, so they pass small files back and forth.

![What each program does, and the files they pass](two-programs.png){width=60%}

## The closest thing to a snapshot

The rows that pass `WHERE` go to the GPU program in four files. This is the closest thing to a snapshot I found.

It's a temporary copy of the 47 rows, but only what the model needs: transcripts and row numbers. The watch numbers aren't in it. Each file lasted under 3 milliseconds.

![The four files sent to the GPU program](to-gpu.png){width=60%}

## The model answers

The viewer also asked how it's so fast. This looks like a big part of it, though I didn't time the query without it.

Every Short gets its own prompt, but the GPU doesn't go one at a time. It handled all 47 as one batch: 19,776 tokens in 0.76 seconds, after the model had loaded.

![Some of the 47 answers](answers.png){width=60%}

## An answer becomes a column

The model doesn't write a sentence. Quail compares its score for "yes" with its score for "no" and keeps the higher one.

Only those answers come back. The main program matches each one to its row, and now it's a column.

![The five files sent back](from-gpu.png){width=60%}

## GROUP BY

So this is what `GROUP BY` reads: 47 rows and 3 columns. Two are numbers that were already in my data. One is the model's answer.

![What GROUP BY reads](group-by-reads.png){width=60%}

The AI work stops here. From this point on, Quail calculates the `GROUP BY` with plain arithmetic. It sorts the rows into a "no" pile and a "yes" pile, counts them, and takes the averages. This is ordinary database work, done by [DataFusion](https://datafusion.apache.org/), the engine Quail is built on.

![Counting and averaging each pile](group-by.png){width=60%}

## The result

38 Shorts don't open with a question and 9 do:

| opens_with_question | shorts | avg_pct_viewed | engaged_pct |
|:--|--:|--:|--:|
| no | 38 | 38.03 | 43.25 |
| yes | 9 | 11.84 | 32.21 |

Because this is a smaller model than the one in the video, some answers differ, so don't read much into the averages. I only wanted to see the steps. The math matches when I redo it without Quail.

## So, was there a snapshot?

Not of the whole table, and not for the `GROUP BY`.

There were 9 short-lived files, all for passing data to and from the model. A similar query without AI wrote none.

![Every file, from the first one made to the result](snapshot.png){width=60%}

There are two limits to what this shows. I could only see files, not copies made in memory. And this is one small query: a much bigger table, a sort or a join could behave differently.
