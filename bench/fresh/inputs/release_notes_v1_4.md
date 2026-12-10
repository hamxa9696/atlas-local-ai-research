# ReceiptSorter 1.4 - release notes (released 2026-12-03)

ReceiptSorter reads a folder of receipt photos and PDFs, sorts them into month folders and writes one CSV for your accountant.

## What is new in 1.4
- Tax split: receipts that mix 8% and 10% items are now read as two separate tax lines.
- Duplicate detector: the same receipt scanned twice is flagged instead of being counted twice.
- Speed: a batch of 240 receipts now takes 38 seconds on a normal office laptop.

## Fixes
- Receipts with a handwritten date no longer crash the import.

Works offline. Windows and Mac.
