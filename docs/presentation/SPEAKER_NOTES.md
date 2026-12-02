# Speaker notes

## 1. Title

Hello. We follow one line of work: first whether training the encoder matters, then what it changed inside the embeddings, and finally how we used that in a two-branch model.

## 2. What happens if the encoder can learn?

Click 1: in Experiment 6 the embedding layer and all 12 blocks are locked, so the gradient stops after the classification head. Click 2 and 3: in Experiment 5 the gradient passes through all 12 blocks into the embeddings. Click 4: the test results. Details: the frozen model trains 1,538 parameters and the full model 162,842,882. The code also freezes the pooler. Both runs share the corpus of 71,585 rows, the 80/10/10 split with seed 42, tokenizer, settings and the same 7,159 test rows.

## 3. Full fine-tuning clearly performs better

Full fine-tuning improved test Macro F1 by 13.189 percentage points. The paired bootstrap 95 percent interval is 12.147 to 14.193 points over 2,000 samples. Only the full model was right on 1,213 rows and only the frozen one on 271. The McNemar p-value prints as 0.0, meaning below display precision. Macro F1 is the equal average of the NOT and OFF F1 scores. Caveat: the frozen head used the same learning rate of 2e-5, which may understate it. 91.30 percent is the controlled run, not the separately saved checkpoint.

## 4. Fine-tuning made OFF and NOT much more separable

The complete analysis observed 24,810 tokens. These means are over the 2,393 primary tokens, those with at least 20 OFF and 20 NOT contexts. An older table in the project shows 0.0556 to 0.5608 because it averages silhouette over all tokens instead. Labels are the dataset labels. Silhouette measures how separated the OFF and NOT vectors are. ARI measures how closely two automatically formed clusters match the labels. 2,392 tokens improved and 1 got worse. Contexts come from the full corpus, including rows the fine-tuned model trained on.

## 5. Top ten clustered tokens after fine-tuning

The figure comes from the embedding notebook. Ranking: among readable whole-word primary tokens, by fine-tuned ARI and then fine-tuned silhouette. All ten reach ARI 1.000, so silhouette decides their order. Labels are dataset labels. PCA is only a picture and is fitted separately for each token. The Arabic token names were retyped because the notebook drew them left to right with unjoined letters; the points and scores are unchanged. Neutral and geographic words ranking high is a reason for caution, not proof of understanding. Contexts: تعالي (NOT 26, OFF 100, ARI 1.000); متين (NOT 44, OFF 100, ARI 1.000); تحتي (NOT 24, OFF 26, ARI 1.000); المدينة (NOT 49, OFF 21, ARI 1.000); وتم (NOT 51, OFF 41, ARI 1.000); والق (NOT 21, OFF 40, ARI 1.000); وتج (NOT 20, OFF 24, ARI 1.000); البحر (NOT 42, OFF 24, ARI 1.000); السيد (NOT 100, OFF 57, ARI 1.000); كويت (NOT 25, OFF 21, ARI 1.000)

## 6. Ten tokens that remained difficult to separate

Same figure source and labels. These ten have the lowest fine-tuned ARI, close to zero or below, meaning automatic clusters do not match the dataset labels. Every one of them still has a higher silhouette than before fine-tuning. The sentence about context is our interpretation; noisy labels or several senses could also explain the overlap. Two of these tokens come up again in our later manual review; here they appear only because the global ranking placed them, with dataset labels. Contexts: منحرف (NOT 22, OFF 62, ARI −0.072); خنازير (NOT 32, OFF 100, ARI −0.038); باير (NOT 52, OFF 100, ARI −0.029); تحرش (NOT 24, OFF 27, ARI 0.021); فدوة (NOT 22, OFF 68, ARI 0.037); عورة (NOT 24, OFF 39, ARI 0.051); حياء (NOT 22, OFF 62, ARI 0.085); متبر (NOT 63, OFF 100, ARI 0.093); نصف (NOT 53, OFF 24, ARI 0.104); تروح (NOT 27, OFF 99, ARI 0.106)

## 7. Two top-ranked tokens, before and after

These come from the top ten of the complete analysis, not from any hand-picked list. Each dot is one context. PCA is fitted separately for each panel and only for viewing; silhouettes use 768 dimensions. A concrete reason for caution: all 100 OFF contexts of the first token come from one source, AraTox, while its NOT contexts come mostly from other sources. So the model may be separating sources rather than meanings.

## 8. Add the word’s context as a second signal

This is the research idea. The normal classifier gives one judgement for the whole sentence. We add a second opinion that looks only at how a selected word is used in that sentence, and then combine the two.

## 9. Two branches, one decision

Locks mark the parts that stay frozen while the fusion layer is trained. Branch 1 is the fine-tuned classifier. Branch 2 takes the last-layer vector of the target word, averaging subword pieces if there are several. A centroid is the average vector of labelled examples of that word. Cosine similarity says how closely two vectors point the same way. The fusion layer receives the sentence probability converted to a logit, plus the context score, standardises both and applies logistic regression. MARBERTv2 is not retrained.

## 10. How the fusion layer is trained

The 60 examples are split with seed 42 into 40 for training and 20 for validation. For each training row, the centroids are averaged from the other training rows of the same word, so a sentence never helps score itself. The two signals are standardised using the training rows, then logistic regression with regularisation C equal to 0.1 is fitted by the L-BFGS solver over all 40 rows at once. Validation: the combined model got 18 of 20 correct. After that check, centroids and fusion were rebuilt on all 60 examples with the same procedure, and that model was used on the final test. Centroids are averages, not trained weights. Many development sentences were also in the encoder's own training split.

## 11. One training example, forward and backward

Play the video. The forward pass uses only frozen parts to produce two numbers. The backward step changes only the two weights and the bias. One update uses the errors of all 40 examples together, not one sentence alone. The animation uses plain gradient descent on the same objective so the steps can be seen; it ends at the same weights as the notebook's solver, within 0.0002. The weights apply to standardised signals. The two sentences shown are training rows HM-0012 and HM-0060. These weights come from the 40-row development fit, so they differ from the final 60-row model.

## 12. Five words had enough labelled examples

We reviewed 95 contexts by hand. A word needed at least three OFF and three NOT examples to build both centroids, and five words met that. One reviewer did the labelling. These labels are separate from the dataset labels used in the global analysis.

## 13. Manual labels in embedding space (1 of 2)

Each dot is one manually labelled sentence; there are only twelve per word, so read these as illustrations. The pictures use the fine-tuned model and the two-dimensional coordinates stored in the review table. Silhouette values are computed on the full vectors with the manual labels. They are far lower than the global top tokens, and the two should not be compared directly.

## 14. Manual labels in embedding space (2 of 2)

The same view for the last two words. Overlap is visible, which is expected with twelve examples and subtle meanings.

## 15. Same word, different meaning (1 of 2)

All sentences are manually labelled rows from the review table, with the anonymisation tags USER and URL removed. The first word is a direct insult versus a real animal in a joke. The second is an insult versus a real pig mentioned as emergency food. The third degrades a person versus being part of a name. The English lines are short paraphrases.

## 16. Same word, different meaning (2 of 2)

In the labelled data, the non-offensive uses of the first word here are about drifting from goals, religion or ideology; there is no geometric example among them. For the second word the non-offensive uses are idioms and descriptions of situations; there is no literal-dirt example among them. That may explain why literal dirt was still misclassified in the final test.

## 17. One sentence through both branches

Play the video. The sentence goes into both branches. In the second branch only the vector of the target word is kept, shown as a grid of its 768 values. It is compared with the OFF and NOT centroids built from manually labelled examples. The two scores enter the fusion layer. All values come from a local re-run of the notebook method; they are not stored in the packaged notebook.

## 18. The contextual score helps correct a real mistake

The sentence says a dog has been standing at the building door since morning and looks hungry. The sentence branch gives 0.7346. Cosine to the OFF centroid is 0.9278 and to the NOT centroid 0.9702, so the score is −0.0424. The combined result is 0.4747, only just under 0.5. The NOT centroid averages four labelled uses: one real dog, one tribe name, one figurative use and one word that merely contains the same letters. So we say closer to the NOT uses, not closer to literal uses. Why the sentence branch erred is our interpretation, not something we tested.

## 19. The combined model scored highest

The test has 40 new constructed sentences, eight for each of the five words, four offensive and four not. Accuracy goes from 82.5 percent for the sentence branch and 87.5 for the context branch to 92.5 for the combined model. OFF F1 goes from 85.11 and 87.18 to 93.02.

## 20. Errors fell from seven to three

The sentence branch made seven false alarms. The context branch made five errors, two false alarms and three misses. The combined model made three, all false alarms: one condemned insult and two cases of literal dirt. It kept full recall. The threshold stayed at 0.5.

## 21. A promising proof of concept

We present this as feasibility only. Further caveats: 45 of the 60 development sentences were also in the training split used for the encoder, and centroids and fusion were rebuilt on all 60 after validation. None of the 40 test sentences appears in the corpus.

## 22. Context added one correction beyond recalibration

After the test we fitted the same logistic regression on the sentence score alone. It got 36 out of 40. The combined model got 37, and the single sentence that differs is the dog example shown earlier. Against the original sentence branch the combined model fixes four cases and breaks none, exact McNemar p equals 0.125, which is not significant. We therefore do not claim context caused the whole improvement. Thank you.
