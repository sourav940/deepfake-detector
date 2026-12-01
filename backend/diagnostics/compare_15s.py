import json

with open('diagnostics/result_15s.json', 'r', encoding='utf-8') as f:
    before = json.load(f)

with open('diagnostics/result_15s_after.json', 'r', encoding='utf-8') as f:
    after = json.load(f)

print('=== COMPARISON: 15s Clip Before vs After Fixes ===\n')

print('Fused Verdict   :', before.get('verdict'), '->', after.get('verdict'))
print('Fused Score     :', round(before.get('score', 0), 4), '->', round(after.get('score', 0), 4))
print('Fused Confidence:', round(before.get('confidence', 0), 4), '->', round(after.get('confidence', 0), 4))
print('Total Time (s)  :', round(before.get('total_time_s', 0), 2), '->', round(after.get('total_time_s', 0), 2))

print('\nPer-Agent Scores & Confidences:')
agents = ['visual', 'temporal', 'frequency', 'audio', 'universal']
for ag in agents:
    s_b = before.get('agent_scores', {}).get(ag, 0.0)
    c_b = before.get('agent_confidences', {}).get(ag, 0.0)
    s_a = after.get('agent_scores', {}).get(ag, 0.0)
    c_a = after.get('agent_confidences', {}).get(ag, 0.0)
    print(f'  {ag:12s}: score {s_b:.4f} -> {s_a:.4f} | conf {c_b:.4f} -> {c_a:.4f}')

print('\nDetailed Metadata Checks:')

# Audio checks
aud_b = before.get('agent_metadata', {}).get('audio', {})
aud_a = after.get('agent_metadata', {}).get('audio', {})
conf_aud = after.get('agent_confidences', {}).get('audio', 0.0)
lag_a = aud_a.get('lag_frames')
rms_inf = aud_a.get('rms_informative')
geo_cov = aud_a.get('geometry_coverage')
print(f'  Audio conf: {conf_aud:.4f} (Criterion <= 0.85: {"PASS" if conf_aud <= 0.85 else "FAIL"})')
print(f'  Audio lag_frames: {aud_b.get("lag_frames")} -> {lag_a} (Criterion not multi-sec: {"PASS" if lag_a is not None and lag_a <= 15 else "FAIL"})')
print(f'  Audio rms_informative: {rms_inf}, runs_used: {aud_a.get("rms_runs_used")}')
print(f'  Audio geometry_coverage: {geo_cov}')

# Frequency checks
freq_b = before.get('agent_metadata', {}).get('frequency', {})
freq_a = after.get('agent_metadata', {}).get('frequency', {})
inp_src = freq_a.get('input_source')
dct_m = freq_a.get('dct_mean')
print(f'  Frequency input_source: {inp_src} (Criterion == "raw_frames": {"PASS" if inp_src == "raw_frames" else "FAIL"})')
print(f'  Frequency dct_mean: {freq_b.get("dct_mean")} -> {dct_m} (Criterion != 1.0: {"PASS" if dct_m != 1.0 else "FAIL"})')

# Universal checks
univ_b = before.get('agent_metadata', {}).get('universal', {})
univ_a = after.get('agent_metadata', {}).get('universal', {})
l_min = univ_a.get('cnn_logit_min')
l_mean = univ_a.get('cnn_logit_mean')
l_max = univ_a.get('cnn_logit_max')
p_mean = univ_a.get('cnn_prob_mean')
n_crops = univ_a.get('cnn_n_crops')
print(f'  Universal CNN logits: min={l_min}, mean={l_mean}, max={l_max}, prob_mean={p_mean}, n_crops={n_crops}')
print(f'  Universal CNN logits reported: {"PASS" if l_mean is not None else "FAIL"}')
