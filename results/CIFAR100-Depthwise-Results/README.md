# CIFAR-100: Standard vs Depthwise LMFRNet

Both training logs contain 200 epochs. Original logs count epochs from 1; Depthwise logs count from 0. Graphs align both to 1–200. Parameter and Conv2d/Linear MAC counts come from the profile-only results reported by the experimenter. Paper reference: Wan & Yao (2024), DOI 10.3390/electronics13010129, Table 4 (75.82%).

Best test accuracy: 76.50% original and 75.84% depthwise (−0.66 percentage points). Parameters decrease by 5.59%; MACs by 15.68%. Logged training time increased from 8223 s to 9145.72 s; hardware and timing comparability have not been established. No inference benchmark is included.

Original checkpoint was inspected and loaded with strict=True into the original 100-class model. Its stored best accuracy is 76.50%. The depthwise checkpoint was not supplied. Original optimizer/scheduler checkpoint settings match initial LR 0.1, momentum 0.9, weight decay 0.0005 and cosine T_max 200; batch size, augmentation, hardware and random seeds were not verified. Test-set best accuracy is descriptive, not an independent final validation estimate.
