# fair_share/llm_real — GPU short name for result directories (sourced by
# run.sh and profile.sh). gpu_tag INDEX prints e.g. l40s, rtxpro4500.
gpu_tag() {
    local name
    name=$(nvidia-smi -i "${1:-0}" --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
    case "$name" in
        *"RTX PRO 4500"*) echo rtxpro4500 ;;
        *"RTX PRO 6000"*) echo rtxpro6000 ;;
        *L40S*) echo l40s ;;
        *T4*)   echo t4 ;;
        *A10*)  echo a10 ;;
        *L4*)   echo l4 ;;
        *)      echo "${name:-gpu}" | tr -cs '[:alnum:]' '_' | tr '[:upper:]' '[:lower:]' | sed 's/^nvidia_//; s/_$//' ;;
    esac
}
