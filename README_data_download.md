# Data download (do this before the assessment)
git clone --depth 1 --filter=blob:none --sparse https://github.com/almaan/her2st.git
cd her2st
git sparse-checkout set --no-cone /data/ST-cnts/H1.tsv.gz /data/ST-spotfiles/H1_selection.tsv /data/ST-imgs/H/H1 /res/ST-cluster/lbl/H1-cluster-annotation.tsv.gz /res/ST-cluster/motivation.csv
# then edit R='...' at the top of analysis.py to the cloned folder
pip install scanpy leidenalg igraph scikit-learn matplotlib
