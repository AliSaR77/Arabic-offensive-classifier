# Final-System Demonstration Checklist

## Before the presentation

1. Place the authorized Experiment 5 bundle in
   `application/website/models/marbertv2_experiment5/`.
2. Verify the `model.safetensors` SHA-256 shown in
   `application/website/README.md`.
3. Activate the prepared environment and run:

   ```bash
   python scripts/verify_final_system.py
   ```

4. Start the application from the repository root:

   ```bash
   python application/website/app.py
   ```

5. Confirm that the model and two-branch status indicators are ready, then keep
   the local URL open before screen sharing.

## Recommended live demonstration order

1. **Single Text:** run one respectful sentence and one explicit offensive
   sentence; point to both probabilities and the responsible-use warning.
2. **Two-Branch:** run a supported word in an offensive context, explain the
   sentence score, centroid-context score, and frozen fusion result.
3. **Fallback:** run a sentence without a supported word and show that Branch 2
   is skipped rather than inventing contextual evidence.
4. **Batch:** upload the supplied example CSV, confirm row preservation, then
   download the results.
5. **Word Trace:** search a reviewed word and explain that corpus retrieval is
   evidence inspection, not centroid training.
6. **Evidence / Model & Results:** show the exact evaluation scope and the
   difference between internal, external, and five-word proof-of-concept scores.
7. **Guide:** end with limitations, privacy, and required human review.

## Backup plan

- Keep screenshots of the seven tabs and the saved benchmark JSON available.
- Keep the presentation videos local; do not depend on internet access.
- If private weights fail to load, show the explicit unavailable state and use
  saved results. Do not substitute an unverified online model.
