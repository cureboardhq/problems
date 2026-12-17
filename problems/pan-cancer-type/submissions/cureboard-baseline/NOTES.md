# Notes

What this does: keeps the 3,000 genes with the largest standard deviation on the training tumours,
standardises them and fits one multinomial logistic regression. No deep learning on purpose.

Ideas left for the next person: the rare types (bile duct, uterine carcinosarcoma, thymus) are what
the macro F1 turns on. Grouping the genes into pathways, or learning on the ranks of the genes inside
each tumour rather than their values, both help when a type has 30 cases.
