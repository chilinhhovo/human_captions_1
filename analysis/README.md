# Reruns (Dec 2026)

Data: public NEXT dataset, `summaries/` folder of https://github.com/nextml/caption-contest-data
(one file per contest; LilUCB where a contest has two).

    python3 build.py <summaries_dir> all.parquet     # 2,297,153 rows, 385 contests
    python3 length.py all.parquet length_bins.csv    # contest-relative length analysis + robustness
    python3 len2.py all.parquet                      # bins used in the article chart
    python3 sim.py ../../cartoon/semantic_similarity_detailed.csv   # AI similarity effect sizes
