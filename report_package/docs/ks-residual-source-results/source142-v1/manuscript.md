# KS residual source: validation pilot

Base passes the recorded development screen: MSE and derivative-composite error must each be at most 1.05 times observation-only Fourier/cubic interpolation.

One selected source seed; validation data were used for checkpoint selection. This is a development heuristic, not confirmation or post-training evidence. Native and Base are both retained. Other physical trade-offs remain relevant even if the screen passes.

| Metric | Interpolation | Native | Base |
|---|---:|---:|---:|
| normalized_mse | 1.2420330800465293e-06 | 1.0139536622295932e-08 | 7.45294116995153e-09 |
| temporal_derivative_error | 0.00012252361767699514 | 8.136730692172579e-07 | 6.542505058860959e-07 |
| spatial_gradient_error | 7.743276697709965e-06 | 1.2929629594278235e-07 | 8.239636266103831e-08 |
| curvature_error | 9.867652439508057e-05 | 6.349963276510476e-06 | 4.112134806707536e-06 |
| energy_relative_error | 5.673347614663491e-05 | 6.0791892592455085e-06 | 2.7320542582364437e-06 |
| production_relative_error | 0.00011919097552212035 | 5.497565222109445e-06 | 2.6342535623666456e-06 |
| dissipation_relative_error | 0.00021213981994430375 | 9.625404424419821e-06 | 3.178389137617745e-06 |
| energy_balance_rms | 0.0015397517378756933 | 0.0006015551923397224 | 0.0006043410993262153 |
| target_energy_balance_rms | 0.0005941374271893974 | 0.0005941374271893974 | 0.0005941374271893974 |
| energy_balance_error | 8.017202015908607e-07 | 3.2934032775381934e-09 | 2.7979937278900265e-09 |
| mean_field_error | 2.975831955732314e-17 | 1.02803805937726e-10 | 4.7283398579448085e-11 |
| pde_residual_mse | 0.4566581792610227 | 0.05577079069617629 | 0.03748036142735731 |
| target_pde_residual_mse | 3.6235390437517133e-06 | 3.6235390437517133e-06 | 3.6235390437517133e-06 |
| spectrum_relative_error | 6.05975238083148e-05 | 7.622444167159113e-06 | 4.258438239479795e-06 |
| derivative_composite_error | 0.00011060007103603787 | 3.581818172863867e-06 | 2.3831926562968164e-06 |
