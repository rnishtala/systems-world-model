# Model artifacts

frozen-models/ holds the three RE2 model directories, each with seeds 42 and 43, training metadata, label audits, a train/config.yaml for local inference with each checkpoint, the original checkpoint layout and the two readout files used in the paper. The post_mean_full probe ranks services. The raw probe supplies the training means for the enhanced presence flags. The model weights and readouts are checked against code/benchmark/pins/{ob,ss,tt}.sha256.

Local training and inference use the [pinned DreamerV3 checkout](https://github.com/danijar/dreamerv3/tree/e01491fad6434b2245a3b8ca201dd7faedcc458c). The [README](README.md) gives the checkout and environment commands. The repeat runner fetches RCAEval at commit 3c3e25f3f50a511beb777117b63ead4acb8fdf5a for BARO, or accepts an existing pinned Git checkout with --upstream. The offline verifier uses the Python standard library.
