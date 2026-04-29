"""Standalone evaluation script for predictions.json against dev.json"""
import json
import os
import re
import string
from collections import Counter

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def normalize_answer(s):
    def remove_articles(text): return re.sub(r'\b(a|an|the)\b', ' ', text)
    def white_space_fix(text): return ' '.join(text.split())
    def remove_punc(text): return ''.join(ch for ch in text if ch not in set(string.punctuation))
    def lower(text): return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(str(s)))))

def f1_score(prediction, ground_truth):
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)
    if normalized_prediction in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return 0, 0, 0
    if normalized_ground_truth in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return 0, 0, 0
    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0: return 0, 0, 0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    return (2 * precision * recall) / (precision + recall), precision, recall

def normalize_sp(sps):
    new_sps = []
    for sp in sps:
        sp = list(sp)
        sp[0] = sp[0].lower()
        new_sps.append(sp)
    return new_sps

def main():
    pred_path = os.path.join(root_dir, "artifacts", "predictions.json")
    gold_path = os.path.join(root_dir, "data", "dev.json")

    print(f"Loading predictions from {pred_path}")
    with open(pred_path, "r", encoding="utf-8") as f:
        prediction = json.load(f)

    print(f"Loading gold from {gold_path}")
    with open(gold_path, "r", encoding="utf-8") as f:
        gold = json.load(f)

    # Only evaluate first 100 samples (matching inference)
    gold = gold[:100]

    metrics = {
        'em': 0, 'f1': 0, 'prec': 0, 'recall': 0,
        'sp_em': 0, 'sp_f1': 0, 'sp_prec': 0, 'sp_recall': 0,
        'evi_em': 0, 'evi_f1': 0, 'evi_prec': 0, 'evi_recall': 0,
        'joint_em': 0, 'joint_f1': 0, 'joint_prec': 0, 'joint_recall': 0
    }

    missing_answer = 0
    missing_sp = 0
    missing_evi = 0

    for dp in gold:
        cur_id = dp['_id']
        can_eval_joint = True

        if cur_id not in prediction.get('answer', {}):
            missing_answer += 1
            can_eval_joint = False
        else:
            pred_ans = prediction['answer'][cur_id]
            gold_ans = dp['answer']
            em = 1 if normalize_answer(pred_ans) == normalize_answer(gold_ans) else 0
            f, p, r = f1_score(pred_ans, gold_ans)
            metrics['em'] += float(em)
            metrics['f1'] += f
            metrics['prec'] += p
            metrics['recall'] += r

        if cur_id not in prediction.get('sp', {}):
            missing_sp += 1
            can_eval_joint = False
        else:
            pred_sp = normalize_sp(set(map(tuple, prediction['sp'][cur_id])))
            gold_sp = normalize_sp(set(map(tuple, dp.get('supporting_facts', []))))
            tp, fp, fn = 0, 0, 0
            for e in pred_sp:
                if e in gold_sp: tp += 1
                else: fp += 1
            for e in gold_sp:
                if e not in pred_sp: fn += 1
            sp_prec = 1.0 * tp / (tp + fp) if tp + fp > 0 else 0.0
            sp_rec = 1.0 * tp / (tp + fn) if tp + fn > 0 else 0.0
            sp_f1 = 2 * sp_prec * sp_rec / (sp_prec + sp_rec) if sp_prec + sp_rec > 0 else 0.0
            sp_em = 1.0 if fp + fn == 0 else 0.0
            metrics['sp_em'] += sp_em
            metrics['sp_f1'] += sp_f1
            metrics['sp_prec'] += sp_prec
            metrics['sp_recall'] += sp_rec

        if cur_id not in prediction.get('evidence', {}):
            missing_evi += 1
            can_eval_joint = False
        else:
            # Evidence evaluation
            def normalize_evi(evidences):
                for idx_1 in range(len(evidences)):
                    for idx_2 in range(len(evidences[idx_1])):
                        evidences[idx_1][idx_2] = ' '.join(evidences[idx_1][idx_2].split()).lower()
                        evidences[idx_1][idx_2] = ''.join(ch for ch in evidences[idx_1][idx_2] if ch not in set(string.punctuation))
                return evidences

            pred_evi = normalize_evi(prediction['evidence'][cur_id])
            gold_evi = normalize_evi(dp.get('evidences', []))
            cur_evi_pred = set(map(tuple, pred_evi))
            gold_evi_pred = set(map(tuple, gold_evi))
            tp, fp, fn = 0, 0, 0
            for e in cur_evi_pred:
                if e in gold_evi_pred: tp += 1
                else: fp += 1
            for e in gold_evi_pred:
                if e not in cur_evi_pred: fn += 1
            evi_prec = 1.0 * tp / (tp + fp) if tp + fp > 0 else 0.0
            evi_rec = 1.0 * tp / (tp + fn) if tp + fn > 0 else 0.0
            evi_f1 = 2 * evi_prec * evi_rec / (evi_prec + evi_rec) if evi_prec + evi_rec > 0 else 0.0
            evi_em = 1.0 if fp + fn == 0 else 0.0
            metrics['evi_em'] += evi_em
            metrics['evi_f1'] += evi_f1
            metrics['evi_prec'] += evi_prec
            metrics['evi_recall'] += evi_rec

        if can_eval_joint:
            joint_prec = p * sp_prec * evi_prec
            joint_recall = r * sp_rec * evi_rec
            if joint_prec + joint_recall > 0:
                joint_f1 = 2 * joint_prec * joint_recall / (joint_prec + joint_recall)
            else:
                joint_f1 = 0.
            joint_em = em * sp_em * evi_em
            metrics['joint_em'] += joint_em
            metrics['joint_f1'] += joint_f1
            metrics['joint_prec'] += joint_prec
            metrics['joint_recall'] += joint_recall

    N = len(gold)
    print(f"\nEvaluated {N} samples (missing: answer={missing_answer}, sp={missing_sp}, evi={missing_evi})")
    print("\n" + "=" * 55)
    print(" [SOTA Evaluation Metrics]")
    print("=" * 55)

    result = {}
    for k in metrics.keys():
        val = round(metrics[k] / N * 100, 2)
        result[k] = val
        print(f"  {k}: {val}")

    # Save metrics
    metrics_path = os.path.join(root_dir, "artifacts", "eval_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"\nMetrics saved to {metrics_path}")

if __name__ == "__main__":
    main()
