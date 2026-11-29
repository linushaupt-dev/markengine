# Form C feasibility

Inspected on 2026-11-08 from real EDGAR filings. Daily indexes for 2026-10-26 to 2026-11-06
list 0 to 5 new Form C and 1 to 8 Form C/A filings per business day. This was an AI check. The
primary_doc.xml of 14 of them (12 distinct offerings from 12 distinct issuers) was fetched.
`tests/fixtures/formc/` holds 8 stripped copies: 7 of those 14 and one C-U progress update
(`scripts/make_formc_fixtures.py`). Individuals' names, street addresses, cities, zips, signer
names, free text compensation and financial interest notes, and part of one amendment note
that referred to a company officer are removed from the fixtures, so the saved files are edited
copies.

## Plain answer

**Form C cannot feed `labeled_rounds.csv` by itself.** `cap_or_pre_money` is a required column
and no Form C field carries a pre money valuation or a valuation cap. Form C is good for
finding rounds and their terms, not for pricing them. It becomes a source of labeled rows only
if a person reads the offering document for each candidate and types the cap or pre money in
by hand, with the document link as `source_url`.

What Form C does give: issuer name, CIK, filing date, instrument type, target and maximum
raise, a price per security, a deadline, and an amendment trail.

## Fields that touch price or valuation

All live under `formData/offeringInformation` unless noted.

| Field | What it holds in the samples | Usable as |
| --- | --- | --- |
| `price` | Price per security. $1.00, $1.12, $5.50, $6.82, $10.00 for equity. For SAFEs, $1.00 in three filings (a one dollar unit of principal) and $2.00 per unit in the other three, which are one offering. | Price per share only for priced equity. Not a valuation. For the $1.00 SAFEs it carries no price information. The $2.00 units convert at that price in two filings and by a valuation range in the latest. |
| `noOfSecurityOffered` | Securities in the target raise. | Target size only. Not shares outstanding. |
| `offeringAmount` | Target (minimum) raise. | A target, not money raised. |
| `maximumOfferingAmount` | Maximum raise. | A ceiling, not money raised. |
| `priceDeterminationMethod` | Free text. Mostly "N/A" or a boilerplate sentence. Once a fixed conversion price, once a Series B post money valuation range of $100M to $510M. | A hint to read by a person. A range is not a cap. |
| `securityOfferedType`, `securityOfferedOtherDesc` | Instrument. See below. | Instrument classification. |
| `headerData/filerInfo/filer/fileNumber` (amendments) and `natureOfAmendment` | Offering file number such as 020-37379, and amendment reason. | Amendment grouping. |

Not present anywhere in the XML: pre money valuation, post money valuation, valuation cap,
shares outstanding, fully diluted capitalization. The word "valuation" appears only in free
text in two of the 14 filings. Because valuation equals price times shares outstanding, even
the priced equity filings with a clean `price` cannot be turned into a valuation from the XML.

The offering statement itself is an attached document. In the filing folders that were listed,
attached PDFs ran up to 41.5 MB. The one opened (a 20.6 MB offering memo file for a priced
common stock offering) had almost no text layer: `pdftotext` returns only a short exhibit
caption from its 98 pages, so reading the rest would need OCR. Another issuer attached several
separate PDFs. Extracting a cap from these documents automatically was not attempted.

## Instrument types seen

| Type | Count among 14 | How it shows up |
| --- | --- | --- |
| Priced equity | 5 | `securityOfferedType` is Common Stock, or Other with a description such as Class B Common Stock. One is an LLC unit. One says "At the issuer's discretion" for price. |
| SAFE | 6 | `securityOfferedType` is Other and the description names a SAFE. Three share the same description, price ($1.00) and maximum ($124,000). Their price method wording is identical in two. |
| Convertible note | 0 | None seen as such. |
| Debt | 1 | `securityOfferedType` is Debt, not stated as convertible. |
| Other | 2 | Revenue participation interests. |

## Other facts that matter

* **Amendments.** A C/A carries no `previousAccessionNumber`. It carries the offering file
  number in `headerData`. The data.sec.gov submissions listing carries `fileNumber` for every
  filing, including the original Form C, so (CIK, file number) identifies one offering. One
  issuer in the sample has one C and three C/A under file number 020-37379. Latest filing wins.
* **Other form types.** C-U (progress update) carries free text such as "final raise amount is
  $807,953.08". C-W is a withdrawal. C-AR is an annual report. C-TR is a termination. The
  amount actually raised exists only as free text in C-U and C-AR, never as a field.
* **Population.** Judging only by issuer names and security types, the 12 include a film
  company, a solar developer, a franchising company and revenue participation offerings. Whether
  any of them is venture backed was not checked. Regulation Crowdfunding
  caps a raise at about $5M per twelve months, so these are tiny rounds.
* **Dates.** The Form C filing date is when the offering opens, not when it closes.

## Consequences for the backtest

Even with every cap typed in by hand, a Form C sample describes crowdfunded companies, which
differ from the early stage venture population the engine is meant for. Treat any result from
it as a statement about crowdfunded rounds only. Every backtest report carries a note on
this selection bias.
