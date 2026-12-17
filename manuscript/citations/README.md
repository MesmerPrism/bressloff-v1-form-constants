# Literature search for Paper I

Search date 17 December 2026. The question is whether someone has already evaluated the **even contoured** cross-minus-self coefficient under the positive third-harmonic convention, identified the crossing rate and tested its direction in the unforced orientation field. The [assessment](../novelty-review.md) separates generic hexagon results from the cortical question.

## Forward citations

| Source and seed | Records retrieved |
|---|---:|
| [OpenAlex, Royal Society paper](https://api.openalex.org/works?filter=cites:W2121881348&per_page=200&page=1&select=id,doi,title,publication_year,ids,abstract_inverted_index), pages 1–3 | 449 |
| [Semantic Scholar, Royal Society paper](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1098/rstb.2000.0769/citations?limit=999&fields=title,year,externalIds) | 447 |
| [Europe PMC, PMID 11316482](https://www.ebi.ac.uk/europepmc/webservices/rest/MED/11316482/citations?format=json&pageSize=1000) | 153 |
| [Semantic Scholar, Nonlinearity companion](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1088/0951-7715/14/4/305/citations?limit=999&fields=title,year,externalIds) | 54 |

[Screening table](screen.csv) contains 520 candidate groups from 1,103 records. Process sources in the order above except that the companion comes before Europe PMC. Match a lower-case title stripped of punctuation, spaces and underscores, then a lower-case DOI without its resolver prefix. Keep the first matching group, first available title and last available DOI. Sort by year then title. The zero-based id belongs only to this snapshot. Source codes oa, s2, ep and citedSym follow the table. There are 423 DOI-bearing groups and 271 with an OpenAlex abstract. The table contains bibliographic details and screening flags only.

Apply the following case-insensitive regular expressions in order. The first match supplies the flag. Reconstruct indexed abstracts by ordering tokens by position.

~~~text
title       hexagon|rolls?\b|planforms?|geometric visual hallucination|pattern formation|bifurcat|hallucinat.*(?:field|model|visual cortex)|(?:field|model|visual cortex).*hallucinat|eigenfunction|anisotrop|crystal|cortical symmetr|corrigendum|erratum
abstract    hexagonal lattice|even contoured|roll solution|stability of rolls|roll pattern|pseudoscalar bifurcation
broader     hexagon|mixed.mode|rolls?\b|hypercolumn|triad|amplitude equations?|contour(ed)? planform|bifurcation.*cortex
~~~

The title screen identified 62 groups. The first abstract pass added one and the broader abstract pass added 16. The 79 titles were triaged for relevance. The 441 others remain searchable. A flag records how a candidate surfaced, independent of how closely it was read. The 2012 review (170) illustrates why manual citation following matters. It is relevant despite a very general title. The generic hexagon papers predating 2001 were located separately. Counts describe retrieval and screening only.

## Targeted checks

- Searched the paper title and DOI with erratum, corrigendum and correction. Checked the [Crossref update query](https://api.crossref.org/works?filter=updates:10.1098/rstb.2000.0769&rows=10) (zero linked updates), [record](https://api.crossref.org/works/10.1098/rstb.2000.0769), [Europe PMC](https://europepmc.org/article/MED/11316482), [OpenAlex](https://openalex.org/W2121881348) and the [author bibliography](https://bressloff.github.io/publications.html). Found no linked correction in the records examined. Direct access to the [publisher page](https://doi.org/10.1098/rstb.2000.0769) returned HTTP 403. Recheck Crossmark or the publisher's article history manually.
- Combined Bressloff, V1 and visual cortex with even contoured, anisotropy, rolls, hexagonal lattice, mixed modes, pattern formation, amplitude equations, numerical continuation and thesis. Repeated searches with years 2025 and 2026. Followed earlier non-cortical work on hexagon thresholds and the two-equal-amplitude family. Excluded copies of our own repository as independent evidence.
- Compared the two typeset versions of the original calculation, the companion's even hexagonal discussion, the 2012 review scenario and the regular-case thresholds in Matthews. The [review](../novelty-review.md) gives equation locators and scope. Abstract comparisons carry less weight than equation checks.
- [Nine reference records](verified.jsonl) correspond to [paper-I.bib](../paper-I.bib). Checked DOI, normalized title, author family names in order, print year where available, volume and pages or article number against Crossref. The 2012 review appeared online in December 2011. The check verifies metadata only.

## What could change the conclusion?

1. Prioritize a full-text check of [The visual cortex as a crystal](https://doi.org/10.1016/S0167-2789(02)00677-2) (19), [Les Houches course](https://doi.org/10.1016/S0924-8099(05)80017-4) (62), the thesis on symmetry breaking (199) and [the book chapter on geometric hallucinations](https://doi.org/10.1002/9781118892794.ch10) (249). Check whether they recalculate the even coefficient, change the eigenfunction convention or supply a computed exchange. A diagram alone cannot settle this.
2. Repeat a subject search in MathSciNet or zbMATH and thesis catalogues. Request an independent human reading and ask the source authors about unpublished corrections before claiming priority. If an earlier sign calculation exists, credit it and evaluate whether the bias sweep and field spectra alone justify a paper. If the same checks already exist, position the work as a replication.
3. Refresh before submission. Index coverage varies and APIs change. OpenAlex's work record listed 464 citations while its filtered result returned 449. Matching by title can merge distinct works or split different versions. Missing abstracts, foreign terminology and work that never cites either seed limit sensitivity. This is a targeted novelty review, with no systematic-review or completeness claim.
