##### compare different postprocessing of PRIOR cost
# X_test = tensor(mdata["rna"].X[test_mask])
# Y_test = tensor(mdata["atac"].X[test_mask])
#
# gene_idx = [list(rna.var_names).index(g) for g in mdata["rna"].var_names]
# peak_idx = [list(atac.var_names).index(p) for p in mdata["atac"].var_names]
# prior_A = tensor(prior_adj[gene_idx][:, peak_idx].todense())
#
# prior_adj_cost = - X_test@prior_A@Y_test.T
#
# # scalar prod with A on same genes
# results["prior_adj"] = predict(cost=prior_adj_cost,
#                                labels=mdata["atac"].obs["celltype"][test_mask].values,
#                                device=device, eps=.01)
# # correlation on A with same genes
# prior_adj_corr = tensor(cdist(X_test.cpu().numpy(), (Y_test@prior_A.T).cpu().numpy(), metric="correlation"))
#
# results["prior_adj_corr"] = predict(cost=prior_adj_corr,
#                                     labels=mdata["atac"].obs["celltype"][test_mask].values,
#                                     device=device, eps=.01)
#
# X_test = tensor(rna.X[test_mask])
# Y_test = tensor(atac.X[test_mask])
# # scalar prod with A on all genes
# full_prior_A = tensor(prior_adj.todense())
# prior_adj_full = - X_test@full_prior_A@Y_test.T
#
# results["prior_adj_full"] = predict(cost=prior_adj_full,
#                                     labels=mdata["atac"].obs["celltype"][test_mask].values,
#                                     device=device, eps=.01)
# # just centering all genes
# centered_u = X_test - torch.mean(X_test, dim=1, keepdim=True)
# v = -full_prior_A@Y_test.T
# centered_v =  v - torch.mean(v, dim=0, keepdim=True)
# prior_adj_full_center = centered_u@centered_v
# results["prior_adj_full_center"] = predict(cost=prior_adj_full_center,
#                                            labels=mdata["atac"].obs["celltype"][test_mask].values,
#                                            device=device, eps=.01)
# # correlation on A with all genes
# prior_adj_full_corr = tensor(cdist(X_test.cpu().numpy(), (Y_test@full_prior_A.T).cpu().numpy(),
#                                    metric="correlation"))
#
# results["prior_adj_full_corr"] = predict(cost=prior_adj_full_corr,
#                                          labels=mdata["atac"].obs["celltype"][test_mask].values,
#                                          device=device, eps=.01)
#
# # correlation on A with all genes
# prior_adj_full_cosine = tensor(cdist(X_test.cpu().numpy(), (Y_test@full_prior_A.T).cpu().numpy(),
#                                      metric="cosine"))
#
# results["prior_adj_full_cosine"] = predict(cost=prior_adj_full_cosine,
#                                            labels=mdata["atac"].obs["celltype"][test_mask].values,
#                                            device=device, eps=.01)
#
# # scalar prod with A on all genes with total norm
# rna_norm = rna.copy()
# sc.pp.normalize_total(rna_norm, target_sum=10000)
# atac_norm = atac.copy()
# sc.pp.normalize_total(atac_norm, target_sum=10000)
# X_test = tensor(rna_norm.X[test_mask])
# Y_test = tensor(atac_norm.X[test_mask])
#
# prior_adj_full_norm = - X_test@full_prior_A@Y_test.T
# results["prior_adj_full_norm"] = predict(cost=prior_adj_full_norm,
#                                          labels=mdata["atac"].obs["celltype"][test_mask].values,
#                                          device=device, eps=.01)


##### compare different postprocessing of LEARNED cost
# X_tr = tensor(mdata["rna"].X[~test_mask])
# Y_tr = tensor(mdata["atac"].X[~test_mask])
#
# A = run_iOT(X=X_tr, Y=Y_tr, X_marg=X_tr, Y_marg=Y_tr, weights=None, eps=0.01, gamma=0.0001)
# X_test = tensor(mdata["rna"].X[test_mask])
# Y_test = tensor(mdata["atac"].X[test_mask])
# learned_cost = X_test@A@Y_test.T
#
# results[f"IOT"] = predict(cost=learned_cost, device=device,
#                           labels=mdata["atac"].obs["celltype"][test_mask].values,
#                           eps=.01,
#                           sink_iter=10000)
# learned_cost_corr = tensor(cdist(X_test.cpu().numpy(), -(Y_test@A.T).cpu().numpy(), metric="correlation"))
# results[f"IOT_corr"] = predict(cost=learned_cost_corr, device=device,
#                           labels=mdata["atac"].obs["celltype"][test_mask].values,
#                           eps=.01,
#                           sink_iter=10000)
#
# learned_cost_cosine = tensor(cdist(X_test.cpu().numpy(), -(Y_test@A.T).cpu().numpy(), metric="cosine"))
# results[f"IOT_cosine"] = predict(cost=learned_cost_cosine, device=device,
#                           labels=mdata["atac"].obs["celltype"][test_mask].values,
#                           eps=.01,
#                           sink_iter=10000)
#
# learned_cost_center = (X_test - torch.mean(X_test, dim=1, keepdim=True))@(A@Y_test.T - torch.mean(A@Y_test.T, dim=0, keepdim=True))
# results[f"IOT_center"] = predict(cost=learned_cost_center, device=device,
#                           labels=mdata["atac"].obs["celltype"][test_mask].values,
#                           eps=.01,
#                           sink_iter=10000)
#
# mdata_norm = mdata.copy()
# sc.pp.normalize_total(mdata_norm["atac"], target_sum=1000)
# X_tr = tensor(mdata_norm["rna"].X[~test_mask])
# Y_tr = tensor(mdata_norm["atac"].X[~test_mask])
#
# A = run_iOT(X=X_tr, Y=Y_tr, X_marg=X_tr, Y_marg=Y_tr, weights=None, eps=0.01, gamma=0.0001)
# X_test = tensor(mdata_norm["rna"].X[test_mask])
# Y_test = tensor(mdata_norm["atac"].X[test_mask])
# learned_cost = X_test@A@Y_test.T
#
# results["IOT_norm"] = predict(cost=learned_cost, device=device,
#                           labels=mdata_norm["atac"].obs["celltype"][test_mask].values,
#                           eps=.01,
#                           sink_iter=10000)



#### Compare different training sizes
# results = {}
# tr_sizes = [0.05, 0.1, 0.5, 1.]
# for tr_size in tr_sizes:
#     tr_mask = np.zeros(n, dtype=bool)
#     full_tr = np.where(test_mask == 0)[0]
#     tr_idx = np.random.choice(full_tr, int(tr_size*len(full_tr)), replace=False)
#     tr_mask[tr_idx] = 1
#     X_tr = tensor(mdata["rna"].X[tr_mask])
#     Y_tr = tensor(mdata["atac"].X[tr_mask])
#
#     A = run_iOT(X=X_tr, Y=Y_tr, X_marg=X_tr, Y_marg=Y_tr, weights=None, eps=0.01, gamma=0.0001)
#     X_test = tensor(mdata["rna"].X[test_mask])
#     Y_test = tensor(mdata["atac"].X[test_mask])
#     learned_cost = X_test@A@Y_test.T
#
#     results[f"IOT_{tr_size}"] = Predict(cost=learned_cost,
#                                         labels=mdata["atac"].obs["celltype"][test_mask].values,
#                                         eps=.01,
#                                         sink_iter=10000)


