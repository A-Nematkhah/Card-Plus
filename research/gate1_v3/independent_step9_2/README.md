# Step 9.2. Independent acquisition and Stage A release

**No-Go for Stage A release.** The acquisition packages are ready. No independently sourced inventory was received and no real candidate pair was matched.

Send only the A packet to one independent author or process and the B packet to the other. The technical briefs are identical so each receives the same task information. The packet label, code, generation context and provenance records stay separate. Keep this internal README, the matching report, historical material, diagnostics and scenario records out of both author contexts. The packets were prepared locally and have not been sent.

The frozen cap is **two to four candidates per family, one complete submission per family**. Four affords up to six within-family contrasts while limiting matching flexibility and cost. An unparseable source is retained with its raw SHA-256 and a null AST digest. A failed submission or missing qualifying pair yields No-Go for this acquisition. One author using two chats, code variants with different hashes, and lack of an online label are insufficient provenance.

## Custody and offline verification

Collect the original JSON from each author. Retain it byte-for-byte in read-only storage with its file SHA-256 and custody receipt. The file contains the candidate source, parent and variant records, creation timestamp, generation instructions, and the access declaration. The sealing tool recomputes exact UTF-8 source SHA-256 and the registry's canonical AST SHA-256. The completed sealed envelope embeds the full inventory and its canonical digest. Archive both first envelopes and their SHA-256 receipts before scoring. The custodian should timestamp the receipts independently and give their canonical digests to the reviewer.

An independent reviewer must resolve possible derivatives using prior source inventory, documented ancestry and the original acquisition records. The script flags exact source and AST aliases and shared declared author/process identities. It depends on the human review for semantic derivation and access claims. Require one review for each first receipt. Resist substitutions by binding the review to the original published canonical inventory digests. The tool refuses inconsistent digests and existing report paths. A hash alone cannot prove identity or stop a custodian from replacing both a seal and its receipt.

Run from the repository root.

```powershell
python -m research.gate1_v3.independent_step9_2.intake seal --inventory A.json --out A.sealed.json
python -m research.gate1_v3.independent_step9_2.intake seal --inventory B.json --out B.sealed.json
python -m research.gate1_v3.independent_step9_2.intake verify --inventory A.sealed.json
python -m research.gate1_v3.independent_step9_2.intake verify --inventory B.sealed.json
python -m research.gate1_v3.independent_step9_2.intake match --inventories A.sealed.json B.sealed.json --reviews reviews.json --out matching.v1.json
```

The review document format is shown below. Use actual canonical seal digests, a stable independently reviewed lineage identifier, the reviewer's name or ID, and an evidence reference linking the original declaration and lineage review. Mark approval false if lineage or previous access remains uncertain.

```json
{
  "schema_version": 1,
  "reviews": [
    {"inventory_sha256": "<A seal>", "lineage_id": "<first lineage>", "reviewer": "<reviewer>", "evidence_reference": "<receipt and review>", "approved_untouched_lineage": false},
    {"inventory_sha256": "<B seal>", "lineage_id": "<second lineage>", "reviewer": "<reviewer>", "evidence_reference": "<receipt and review>", "approved_untouched_lineage": false}
  ]
}
```

Matching reads the SHA-256-bound Step 9.1 preregistration and uses the existing restricted executor. It uses complete full-trajectory reward distributions, archived episode outcome AUC, the verified Step 7 common-prefix safety and progress scoring, and Step 8 centered effective support including loss of each scenario in turn. Within each eligible family, the first qualifying pair in ascending source-hash order is selected. It reads development artifacts only. The acquisition package creates no reward code for submission and performs no policy execution.

## Stage A release checklist

- [x] Freeze the inventory limit and two standalone blind briefs.
- [x] Prepare neutral provenance and submission schema, sealing tools and matching report template.
- [ ] Receive and publish receipts for both first complete inventories.
- [ ] Obtain independent lineage attestations bound to those receipts.
- [ ] Run exact eligibility and frozen matching once on the sealed inventories. Preserve every rejection.
- [ ] Review actual source and AST hashes, matched contrasts and blinded order. If a family has no qualifying pair, record No-Go.
- [ ] Separately confirm the Step 9.1 scheduler binding and obtain explicit Stage B execution approval after Stage A release. Stage C needs its own later approval.

## Existing reward and result files

The identifiable local reward zoos and 30-reward historical registry remain development inputs. They can serve as controls, prior-source or derivative checks, and historical comparisons where the protocol is compatible. Their scored or previously examined families cannot substitute for blind submissions. No newly attached reward/result inventory was identifiable in this turn. To classify additional files, provide the file or path, original source and lineage, whether the authors saw earlier work, and the protocol, seeds and scenario identities for any results.
