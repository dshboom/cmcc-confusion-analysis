import json
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
from collections import defaultdict
from tqdm import tqdm
import argparse
import os
from datetime import datetime

def expand_path(path):
    """展开路径中的~符号"""
    return os.path.expanduser(path)

def load_cmcc_data(data_path):
    """加载CMCC数据 - 支持JSON数组格式"""
    data = []
    print(f"Loading data from: {data_path}")
    
    with open(data_path, 'r', encoding='utf-8') as f:
        content = f.read().strip()
        try:
            # 尝试作为JSON数组加载
            data = json.loads(content)
            print(f"Successfully loaded as JSON array")
        except json.JSONDecodeError:
            # 如果不是JSON数组，尝试按行加载
            print(f"Not a JSON array, trying line-by-line format...")
            f.seek(0)
            for line in f:
                line = line.strip()
                if line:
                    try:
                        data.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            print(f"Successfully loaded line-by-line")
    
    print(f"Loaded {len(data)} samples")
    return data

def analyze_confusion(predictions, true_labels, confidence_scores, sample_data):
    """分析每个类最容易混淆的其他类 - 增强版"""
    confusion_dict = defaultdict(lambda: defaultdict(lambda: {
        'count': 0, 
        'samples': [],
        'avg_confidence': 0.0,
        'confidences': []
    }))
    
    # 遍历每个样本
    for idx, (pred, true, conf) in enumerate(zip(predictions, true_labels, confidence_scores)):
        if pred != true:
            # 记录混淆样本
            confusion_dict[true][pred]['count'] += 1
            confusion_dict[true][pred]['confidences'].append(float(conf))
            
            if len(confusion_dict[true][pred]['samples']) < 5:  # 最多保存5个样本
                # 计算文本特征
                text = sample_data[idx]['word_mf2']
                text_len = len(text)
                turn_count = sample_data[idx].get('sentence_sep', '').count('[SEP]') + 1
                
                confusion_dict[true][pred]['samples'].append({
                    'index': idx,
                    'true_label': int(true),
                    'pred_label': int(pred),
                    'confidence': round(float(conf), 4),
                    'text_preview': text[:300] + '...',
                    'text_length': text_len,
                    'dialogue_turns': turn_count,
                    'label_raw': sample_data[idx].get('label_raw', '')
                })
    
    # 计算平均置信度
    for true_label in confusion_dict:
        for pred_label in confusion_dict[true_label]:
            confs = confusion_dict[true_label][pred_label]['confidences']
            if confs:
                confusion_dict[true_label][pred_label]['avg_confidence'] = round(sum(confs) / len(confs), 4)
            del confusion_dict[true_label][pred_label]['confidences']  # 删除原始列表节省空间
    
    return confusion_dict

def predict_and_evaluate(args):
    # 展开路径中的~
    model_path = expand_path(args.model_path)
    lora_checkpoint = expand_path(args.lora_checkpoint)
    data_path = expand_path(args.data_path)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # 1. 加载数据
    train_file = os.path.join(data_path, 'merged_all.json')
    if not os.path.exists(train_file):
        # 尝试train_new.json
        train_file = os.path.join(data_path, 'train_new.json')
        if not os.path.exists(train_file):
            raise FileNotFoundError(f"Neither merged_all.json nor train_new.json found in {data_path}")
    
    train_data = load_cmcc_data(train_file)
    
    # 2. 加载tokenizer和模型
    print(f"\nLoading tokenizer from: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, add_prefix_space=True)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.pad_token = tokenizer.eos_token
    
    print(f"Loading base model from: {model_path}")
    model = AutoModelForSequenceClassification.from_pretrained(
        pretrained_model_name_or_path=model_path,
        num_labels=args.num_labels,
        torch_dtype=torch.bfloat16,
        device_map='cuda'
    )
    model.config.pad_token_id = model.config.eos_token_id
    
    # 3. 加载LoRA适配器
    print(f"Loading LoRA adapter from: {lora_checkpoint}")
    model = PeftModel.from_pretrained(model, lora_checkpoint)
    model.eval()
    print(f"LoRA adapter loaded successfully")
    
    # 4. 进行预测
    print(f"\nStarting predictions (batch_size={args.batch_size}, max_len={args.max_len})")
    predictions = []
    true_labels_all = []
    confidence_scores = []
    
    for i in tqdm(range(0, len(train_data), args.batch_size), desc="Predicting"):
        batch_data = train_data[i:i+args.batch_size]
        texts = [item['word_mf2'] for item in batch_data]
        true_labels = [item['c_numerical'] for item in batch_data]
        true_labels_all.extend(true_labels)
        
        # Tokenize
        inputs = tokenizer(
            texts,
            truncation=True,
            max_length=args.max_len,
            padding=True,
            return_tensors='pt'
        ).to(device)
        
        # 预测
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            pred_labels = torch.argmax(logits, dim=-1).cpu().numpy()
            # 修复BFloat16问题：先转为float32再转numpy
            max_probs = probs.max(dim=-1).values.float().cpu().numpy()
            
            predictions.extend(pred_labels.tolist())
            confidence_scores.extend(max_probs.tolist())
        
        # 定期清理GPU缓存
        if i % (args.batch_size * 10) == 0:
            torch.cuda.empty_cache()
    
    # 5. 分析混淆情况
    print("\nAnalyzing confusion patterns...")
    confusion_dict = analyze_confusion(predictions, true_labels_all, confidence_scores, train_data)
    
    # 6. 收集所有误分类样本的详细信息
    print("Collecting detailed misclassification data...")
    misclassified_samples = []
    high_confidence_errors = []
    
    for idx, (pred, true, conf) in enumerate(zip(predictions, true_labels_all, confidence_scores)):
        if pred != true:
            sample = train_data[idx]
            text = sample['word_mf2']
            
            error_info = {
                'index': idx,
                'true_label': true,
                'predicted_label': pred,
                'confidence': round(float(conf), 4),
                'text_length': len(text),
                'dialogue_turns': sample.get('sentence_sep', '').count('[SEP]') + 1,
                'text_preview': text[:200] + '...',
                'full_text': text if args.save_full_text else text[:500] + '...',
                'label_raw': sample.get('label_raw', ''),
                'sentence_sep_preview': sample.get('sentence_sep', '')[:200] + '...'
            }
            misclassified_samples.append(error_info)
            
            # 高置信度错误（置信度 > 0.8）
            if conf > 0.8:
                high_confidence_errors.append(error_info)
    
    # 7. 计算类别性能统计
    print("Computing class-level statistics...")
    unique_true_labels = sorted(set(true_labels_all))
    class_performance = {}
    
    for true_label in unique_true_labels:
        total_true = true_labels_all.count(true_label)
        correct_true = sum(1 for p, t in zip(predictions, true_labels_all) if p == t and t == true_label)
        predicted_as_label = sum(1 for p in predictions if p == true_label)
        
        acc = correct_true / total_true if total_true > 0 else 0
        precision = correct_true / predicted_as_label if predicted_as_label > 0 else 0
        recall = acc
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        # 计算该类样本的平均长度
        class_samples = [train_data[i] for i, t in enumerate(true_labels_all) if t == true_label]
        avg_length = sum(len(s['word_mf2']) for s in class_samples) / len(class_samples) if class_samples else 0
        
        class_performance[str(true_label)] = {
            'total_samples': total_true,
            'correct': correct_true,
            'wrong': total_true - correct_true,
            'accuracy': round(acc, 4),
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'f1_score': round(f1, 4),
            'avg_text_length': round(avg_length, 1),
            'most_confused_with': []
        }
    
    # 8. 构建完整混淆矩阵
    confusion_matrix = {}
    for true_label in unique_true_labels:
        confusion_matrix[str(true_label)] = {}
        for pred_label in unique_true_labels:
            count = sum(1 for p, t in zip(predictions, true_labels_all) 
                       if p == pred_label and t == true_label)
            if count > 0:
                confusion_matrix[str(true_label)][str(pred_label)] = count
    
    # 9. 填充混淆分析和most_confused_with
    confusion_analysis = {}
    for true_label in unique_true_labels:
        if true_label in confusion_dict:
            confused_classes = confusion_dict[true_label]
            sorted_confused = sorted(confused_classes.items(), 
                                   key=lambda x: x[1]['count'], 
                                   reverse=True)
            
            confusion_analysis[str(true_label)] = {}
            for pred_label, info in sorted_confused[:args.top_k]:
                confusion_analysis[str(true_label)][str(pred_label)] = {
                    'count': info['count'],
                    'percentage': round(info['count'] / true_labels_all.count(true_label) * 100, 2),
                    'avg_confidence': info['avg_confidence'],
                    'samples': info['samples'][:args.num_samples] if args.show_samples else []
                }
                
                # 添加到类别性能
                class_performance[str(true_label)]['most_confused_with'].append({
                    'class': pred_label,
                    'count': info['count'],
                    'percentage': round(info['count'] / true_labels_all.count(true_label) * 100, 2)
                })
    
    # 10. 找出表现最好和最差的类别
    sorted_classes = sorted(class_performance.items(), key=lambda x: x[1]['f1_score'])
    worst_classes = [{'class': c, 'f1': p['f1_score'], 'accuracy': p['accuracy']} 
                     for c, p in sorted_classes[:5]]
    best_classes = [{'class': c, 'f1': p['f1_score'], 'accuracy': p['accuracy']} 
                    for c, p in sorted_classes[-5:][::-1]]
    
    # 11. 输出结果到控制台
    print("\n" + "="*80)
    print("混淆分析结果（每个真实类别最容易被误判为的其他类别）")
    print("="*80)
    
    correct = sum(1 for p, t in zip(predictions, true_labels_all) if p == t)
    accuracy = correct / len(predictions)
    print(f"\n整体准确率: {accuracy:.4f} ({correct}/{len(predictions)})")
    print(f"总混淆样本数: {len(predictions) - correct}")
    print(f"高置信度错误(>0.8): {len(high_confidence_errors)}")
    
    for true_label in unique_true_labels:
        if str(true_label) in confusion_analysis:
            analysis = confusion_analysis[str(true_label)]
            if analysis:
                total_true = true_labels_all.count(true_label)
                correct_true = sum(1 for p, t in zip(predictions, true_labels_all) 
                                 if p == t and t == true_label)
                acc = correct_true / total_true if total_true > 0 else 0
                
                print(f"\n真实类别 {true_label} (样本数: {total_true}, 准确率: {acc:.3f}):")
                for pred_label, info in analysis.items():
                    print(f"  → 被误判为类别 {pred_label}: {info['count']} 次 ({info['percentage']}%, 平均置信度: {info['avg_confidence']:.3f})")
                    if args.show_samples and 'samples' in info:
                        print(f"    混淆样本示例:")
                        for sample in info['samples'][:args.num_samples]:
                            print(f"      - [{sample['index']}] 长度:{sample['text_length']} 轮次:{sample['dialogue_turns']} 置信度:{sample['confidence']}")
                            print(f"        {sample['text_preview']}")
    
    # 12. 保存详细结果到JSON
    output_data = {
        'summary': {
            'total_samples': len(predictions),
            'accuracy': round(accuracy, 4),
            'correct_predictions': correct,
            'wrong_predictions': len(predictions) - correct,
            'high_confidence_errors': len(high_confidence_errors),
            'total_classes': len(unique_true_labels),
            'evaluation_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        },
        'config': {
            'model_path': model_path,
            'lora_checkpoint': lora_checkpoint,
            'data_file': train_file,
            'batch_size': args.batch_size,
            'max_len': args.max_len,
            'top_k': args.top_k,
            'num_labels': args.num_labels
        },
        'class_performance': class_performance,
        'worst_performing_classes': worst_classes,
        'best_performing_classes': best_classes,
        'confusion_matrix': confusion_matrix,
        'confusion_analysis': confusion_analysis,
        'misclassified_samples': misclassified_samples[:1000],  # 限制最多1000个
        'high_confidence_errors': high_confidence_errors[:100]
    }
    
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    print(f"\n{'='*80}")
    print(f"详细结果已保存到: {args.output_file}")
    print(f"文件大小: {os.path.getsize(args.output_file) / 1024 / 1024:.2f} MB")
    print(f"{'='*80}")
    
    torch.cuda.empty_cache()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CMCC意图分类评估与混淆分析')
    parser.add_argument('--model_path', type=str, default='~/SFTM/model',
                       help='基础模型路径')
    parser.add_argument('--lora_checkpoint', type=str, 
                       default='~/SFTM/intent-detection_uni/ckpt/cmcc-qwen/qwen-cmcc-seed1-20260417_113448/checkpoint-12800',
                       help='LoRA checkpoint路径')
    parser.add_argument('--data_path', type=str, default='~/SFTM/data',
                       help='数据路径')
    parser.add_argument('--max_len', type=int, default=512,
                       help='最大序列长度')
    parser.add_argument('--num_labels', type=int, default=34,
                       help='类别数量')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='批处理大小')
    parser.add_argument('--top_k', type=int, default=3,
                       help='显示前k个最容易混淆的类别')
    parser.add_argument('--num_samples', type=int, default=2,
                       help='每个混淆类别显示的样本数')
    parser.add_argument('--show_samples', action='store_true',
                       help='是否在控制台显示混淆样本')
    parser.add_argument('--save_full_text', action='store_true',
                       help='是否保存完整文本（会增加JSON文件大小）')
    parser.add_argument('--output_file', type=str, default='confusion_analysis_enhanced.json',
                       help='输出文件路径')
    
    args = parser.parse_args()
    
    predict_and_evaluate(args)
