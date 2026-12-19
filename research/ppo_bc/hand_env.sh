# Source with hand name and an absolute work directory.
case "$1" in
  wuji) host=$WUJI_HOST; teacher=$WUJI_TEACHER; export PPO_TASK_CONFIG=${WUJI_CONFIG:?} ;;
  allegro) host=$ALLEGRO_HOST; teacher=$ALLEGRO_TEACHER; export PPO_TASK_CONFIG=${ALLEGRO_CONFIG:?} ;;
  sharpa) host=$SHARPA_HOST; teacher=$SHARPA_TEACHER; export PPO_TASK_CONFIG=${SHARPA_CONFIG:?} ;;
  *) exit 2 ;;
esac
test -s "$teacher"
here=$BC_REPO/research/ppo_bc
export PATH="$DEX_ENV/bin:$PATH"
export PYTHONPATH="$host:${DEX_COMPAT:+$DEX_COMPAT:}$BC_REPO/research/dextreme_hands:$BC_REPO/research/dppo:$here"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MAX_JOBS=2
unset FIXED_PLAY
export PPO_TEACHER="$teacher"
export TORCH_EXTENSIONS_DIR="$2/ext/$(hostname -s)"
unset ACTION_BENCH_BUNDLE EIGENDEXPLORE_SETTINGS ACTION_BENCH_RUN_DIR
cd "$host"
