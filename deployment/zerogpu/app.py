import os
# Set before importing the scientific libraries.
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')
import spaces
import time
import math
import gradio as gr
from src.inference import predict, DISPLAY_CLASSES
from functools import partial
from src.session_mask import resolve_mask, validate_image
from src.baselines import GLOBAL_MODELS
from src.robustness import CONDITIONS, run_pairs

OPTIONS = [('MQ-LGNet (proposed)', 'E11_MQLGNet'), ('Fixed fusion', 'E11A_Fixed_Fusion'), ('Adaptive fusion', 'E11B_Adaptive_Fusion'), ('MobileNetV3-Large', 'E03_MobileNetV3_Large'), ('ResNet18', 'E02_ResNet18'), ('EfficientNet-B0', 'E04_EfficientNet_B0'), ('DenseNet121', 'E05_DenseNet121')]
NAMES = {value: name for name, value in OPTIONS}
CSS = '''
.gradio-container { max-width: 1320px !important; margin: auto !important; }
#pv-header { padding: 24px 28px; border-radius: 16px; background: #12344a; color: #fff; margin-bottom: 8px; }
#pv-header h1, #pv-header p, #pv-header strong { color: #fff !important; }
#pv-header h1 { font-size: 32px; margin: 0 0 4px; letter-spacing: -0.6px; }
#pv-header p { margin: 5px 0; }
#pv-disclaimer { border-left: 3px solid #b7791f; padding: 8px 14px; }
#pv-result { padding: 14px; border-radius: 10px; border: 1px solid var(--border-color-primary); min-height: 100px; }
#pv-result h2 { margin-top: 0; }
#pv-footer { text-align: center; opacity: .8; }
'''
GPU_DEVICE = "cuda"  # Used only within allocated ZeroGPU callbacks.
CONFIDENCE_THRESHOLD = 0.80  # Provisional research threshold, not clinically calibrated.

INITIAL = '### Awaiting input\nUpload a de-identified frontal chest X-ray, then generate a mask or run prediction.'


def blank_results(status=INITIAL):
    return [status, [], '', [], None, None, None, None]


def confidence_decision(probabilities):
    values = [float(v) for v in probabilities]
    if (len(values) != len(DISPLAY_CLASSES)
            or any(not math.isfinite(v) or not 0 <= v <= 1 for v in values)
            or not math.isclose(sum(values), 1.0, rel_tol=1e-5, abs_tol=1e-6)):
        raise ValueError('Invalid model scores.')
    best = max(range(len(values)), key=values.__getitem__)
    top = values[best]
    accepted = top >= CONFIDENCE_THRESHOLD
    return DISPLAY_CLASSES[best], top, accepted


def mask_preview(image, manual, source, cache):
    try:
        _, mask, cache, note, _ = resolve_mask(image, manual, source, cache, force=True)
        return [cache, mask, note] + blank_results('### Mask preview ready\nInspect the mask before running prediction.')
    except ValueError as e:
        return [None, None, str(e)] + blank_results('### Input not accepted')
    except Exception as e:
        print('Mask generation error:', type(e).__name__, str(e), flush=True)
        return [None, None, 'Mask generation failed. See server terminal.'] + blank_results('### Mask generation failed')


def run(experiment, image, manual, source, cache, explain=False):
    start = time.perf_counter()
    mask = None
    note = ''
    try:
        if experiment in GLOBAL_MODELS:
            image = validate_image(image)
            note = 'Global-image model: lung mask not required. Existing session mask is retained for fusion models.'
            accepted = True
        else:
            image, mask, cache, note, accepted = resolve_mask(image, manual, source, cache)
        if not accepted:
            return [cache, mask, note] + blank_results('### Prediction blocked\nAutomatic mask failed the coverage rule. Inspect the mask or supply a matching manual mask.')
        if experiment not in NAMES:
            raise ValueError('Select a registered classification model.')
        t = time.perf_counter()
        r = predict(experiment, image, mask, explain=explain, device=GPU_DEVICE)
        elapsed = time.perf_counter() - t
        total = time.perf_counter() - start
        top_class, top_score, accepted = confidence_decision(r['probabilities'])
        scores = [[c, f'{float(v):.4%}'] for c,v in zip(DISPLAY_CLASSES, r['probabilities'])]
        fusion = (f"Global: {1-r['alpha']:.2%}   |   Lung: {r['alpha']:.2%}" if r['alpha'] is not None else "Not applicable — global-image classifier")
        quality = [[n, round(float(v),6)] for n,v in zip(['Coverage','Asymmetry','Bounding-box occupancy','Validity'],r['quality'])] if r['quality'] is not None else []
        if accepted:
            status = f"## {top_class}\n**Accepted by provisional score rule (research output only)**"
        else:
            status = "## Uncertain — prediction withheld\n**The top score is below the confidence threshold.**"
        status += (f"\n\n**{NAMES[experiment]}** · {'Global image only' if experiment in GLOBAL_MODELS else source + ' mask'}"
                   f"\n\nHighest-scoring supported class: {top_class}"
                   f"\n\nTop model score: {top_score:.2%} | Required: {CONFIDENCE_THRESHOLD:.0%}"
                   f"\n\nClassification{' + explanation' if explain else ''}: {elapsed:.3f} s | Pipeline: {total:.3f} s")
        if not accepted:
            status += ('\n\nNo final class is assigned by this decision rule. '
                       'Raw scores and any heatmaps are retained for research inspection only.')
        status += ('\n\nThis score rule cannot reliably detect unsupported diseases. '
                   'Passing it does not establish a medically normal or correct diagnosis.')
        if r['warnings']:
            status += '\n\n' + '\n\n'.join(r['warnings'])
        if not explain:
            status += '\n\nSelect **Explain prediction** to calculate Grad-CAM for the highest-scoring class, even if the prediction is withheld.'
        return [cache, mask, note, status, scores, fusion, quality, r['mask'], r['lung'], r['global_cam'], r['lung_cam']]
    except ValueError as e:
        # User-facing validation messages are fixed by our code.
        print('Input or model error:', str(e), flush=True)
        return [cache, mask, note or 'Check image and mask inputs.'] + blank_results('### Prediction unavailable\nCheck inputs and model configuration. See terminal for details.')
    except Exception as e:
        print('Prediction error:', type(e).__name__, str(e), flush=True)
        return [cache, mask, note or 'See server terminal.'] + blank_results('### Prediction failed\nSee terminal for details.')


@spaces.GPU(duration=60)
def compare_models(selected, image, manual, source, cache):
    try:
        image = validate_image(image)
        selected = [e for e in NAMES if e in (selected or [])]
        if not selected:
            raise ValueError('Select at least one model.')
    except ValueError as e:
        return cache, None, str(e), [], str(e)
    start = time.perf_counter()
    mask = None
    mask_ok = False
    note = 'No mask required for selected global models.'
    if any(e not in GLOBAL_MODELS for e in selected):
        try:
            image, mask, cache, note, mask_ok = resolve_mask(image, manual, source, cache)
        except Exception as e:
            print('Comparison mask error:', type(e).__name__, str(e), flush=True)
            note = 'Mask unavailable; fusion models blocked.'
    rows = []
    for exp in selected:
        if exp not in GLOBAL_MODELS and not mask_ok:
            rows.append([NAMES[exp], 'Blocked: mask unavailable or rejected', '—', '—', *(['—']*4), '—'])
            continue
        try:
            t = time.perf_counter()
            result = predict(exp, image, None if exp in GLOBAL_MODELS else mask, device=GPU_DEVICE)
            seconds = time.perf_counter() - t
            top_class, top_score, accepted = confidence_decision(result['probabilities'])
            rows.append([NAMES[exp], top_class if accepted else 'Uncertain — withheld', top_class, f'{top_score:.2%}',
                         *[f'{float(p):.2%}' for p in result['probabilities']], f'{seconds:.3f}'])
        except Exception as e:
            print('Comparison error:', exp, type(e).__name__, str(e), flush=True)
            rows.append([NAMES[exp], 'Unavailable — see terminal', '—', '—', *(['—']*4), '—'])
    return cache, mask, note, rows, f'Compared {len(selected)} selected models in {time.perf_counter()-start:.3f} s (includes loading and mask generation if needed). Raw scores are not accuracy or evidence of clinical correctness.'


def blank_lab(message='Inputs changed; run the robustness experiment again.'):
    return [message,None,None,None,None,[],[],'No Grad-CAM requested.',None,None,None,None]


@spaces.GPU(duration=60)
def robustness_lab(image, manual, source, cache, selected, condition, explain_model):
    try:
        selected = [e for e in NAMES if e in (selected or [])]
        if not selected:
            raise ValueError('Select at least one model.')
        if explain_model != 'none' and explain_model not in selected:
            raise ValueError('Select the explanation model in the comparison list.')
        image, mask, cache, note, ok = resolve_mask(image, manual, source, cache)
        if not ok:
            return [cache,mask,note]+blank_lab('Original automatic mask failed coverage guard. Inspect or supply a matching mask.')
        result = run_pairs(image,mask,condition,selected,NAMES,partial(predict, device=GPU_DEVICE),confidence_decision,explain_model)
        return [cache,mask,note]+result
    except ValueError as e:
        return [cache,None,'Check original image and mask.']+blank_lab(str(e))
    except Exception as e:
        print('Robustness lab error:',type(e).__name__,str(e),flush=True)
        return [cache,None,'See terminal.']+blank_lab('Experiment unavailable; see server terminal.')


@spaces.GPU(duration=60)
def classify(experiment, image, manual, source, cache):
    return run(experiment, image, manual, source, cache, False)


@spaces.GPU(duration=60)
def explain(experiment, image, manual, source, cache):
    return run(experiment, image, manual, source, cache, True)


def reset_image():
    return [None, None, None, 'New image: generate a fresh mask.'] + blank_results()


def reset_source(source):
    return [gr.update(visible=source=='Manual'), None, 'Automatic mode reuses the matching session mask.' if source=='Automatic' else 'Upload a matching manual mask.'] + blank_results()


def reset_manual():
    return [None, 'Manual mask changed. Run prediction again.'] + blank_results()


def reset_model():
    return blank_results('### Model changed\nRun prediction again. A matching automatic mask can be reused.')


with gr.Blocks(title='PulmoVision | Research platform', analytics_enabled=False, delete_cache=(900,1800)) as demo:
    gr.Markdown('# PulmoVision\n**MQ-LGNet · Chest radiograph research platform**\n\nLung-guided classification / Explainable AI / Robustness research', elem_id='pv-header')
    gr.Markdown('**Academic demonstration only — not for medical diagnosis.** Upload only authorized, de-identified frontal chest X-ray PNG/JPEG images. Model scores are not clinical probabilities. Other image types are unsupported; the app cannot reliably detect all invalid inputs.', elem_id='pv-disclaimer')
    state = gr.State(value=None, time_to_live=1800)
    with gr.Tab('Image analysis'):
        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                gr.Markdown('## 01 / Input')
                image = gr.Image(type='pil', image_mode='L', format='png', label='Chest radiograph', sources=['upload'], height=300, buttons=['fullscreen'])
                model = gr.Dropdown(choices=OPTIONS,value='E11_MQLGNet',label='Classification architecture')
                source = gr.Radio(['Automatic','Manual'], value='Automatic', label='Mask source')
                manual = gr.Image(type='pil',image_mode='L',format='png',label='Matching manual mask (white lungs)',sources=['upload'],height=230,visible=False,buttons=['fullscreen'])
                generate = gr.Button('Generate new mask / preview', variant='secondary')
                preview = gr.Image(label='Mask preview',format='png',interactive=False,height=230,buttons=['fullscreen'])
                mask_status = gr.Markdown('Automatic mask will be reused for the same image in this session.')
                with gr.Row():
                    submit = gr.Button('Run prediction',variant='primary')
                    xai = gr.Button('Explain prediction')
                clear = gr.Button('Clear session images and results', variant='secondary')
            with gr.Column(scale=6):
                gr.Markdown('## 02 / Classification')
                status = gr.Markdown(INITIAL, elem_id='pv-result')
                gr.Markdown(f'**Confidence rule:** top softmax score ≥ {CONFIDENCE_THRESHOLD:.0%}. Below this threshold, the final class is withheld. This is not an OOD detector.')
                scores = gr.Dataframe(headers=['Supported class','Raw model score'],datatype=['str','str'],interactive=False,label='Raw four-class scores (not final decisions)')
                fusion = gr.Textbox(label='Feature mixing coefficients',interactive=False)
                gr.Markdown('Mixing coefficients describe feature fusion, not causal attribution.')
                quality = gr.Dataframe(headers=['Mask descriptor','Value'],datatype=['str','number'],interactive=False)
                gr.Markdown('Validity is a coverage heuristic, not verified anatomical quality.')
        gr.Markdown('## 03 / Lung-guided representation')
        with gr.Row():
            out_mask = gr.Image(label='Processed binary mask (224 × 224)',interactive=False,height=250,format='png')
            lung = gr.Image(label='Lung-guided image (224 × 224)',interactive=False,height=250,format='png')
        gr.Markdown('## 04 / Explainable AI\nGrad-CAM targets the highest-scoring supported class, even when the final prediction is withheld. Each map is independently normalized. Highlighted regions are model activations, not verified pathology or clinical explanations.')
        with gr.Row():
            global_cam = gr.Image(label='Global branch Grad-CAM',interactive=False,height=300,format='png')
            lung_cam = gr.Image(label='Lung branch Grad-CAM',interactive=False,height=300,format='png')
        gr.Markdown('## 05 / Model comparison\nCompare predictions for the same image. Fusion models share one mask; conventional CNNs use the full image only. The provisional 80% rejection rule applies to each model separately. A higher score is not necessarily a better prediction.')
        selected_models = gr.CheckboxGroup(choices=OPTIONS, value=list(NAMES), label='Models to compare')
        compare = gr.Button('Compare selected models', variant='primary')
        comparison_table = gr.Dataframe(headers=['Architecture','Decision','Top supported class','Top score',*DISPLAY_CLASSES,'Model time (s)'], datatype=['str']*9, interactive=False, label='Single-image comparison')
        comparison_status = gr.Markdown('Run a comparison after uploading a radiograph.')
    with gr.Tab('Robustness lab'):
        gr.Markdown('## Controlled single-image perturbation experiment\nUse the radiograph and mask source from **Image analysis**. This research-only lab deliberately permits damaged masks after the original mask is resolved. It never assigns a final class from a perturbed input or updates the ordinary prediction decision. Perturbations use the V3.2 settings at 224 × 224; shift is always toward image-right, half-mask removes image-left, noise uses seed 42. Shuffled masks are omitted because this is a single-image lab.')
        lab_selected = gr.CheckboxGroup(choices=OPTIONS,value=['E11_MQLGNet','E11A_Fixed_Fusion','E11B_Adaptive_Fusion','E03_MobileNetV3_Large'],label='Architectures')
        with gr.Row():
            condition = gr.Dropdown(choices=CONDITIONS,value='erosion_severe',label='Perturbation')
            lab_explain = gr.Dropdown(choices=[('None (faster)','none')]+OPTIONS,value='none',label='Optional Grad-CAM model')
        lab_run = gr.Button('Run paired robustness experiment',variant='primary')
        lab_status = gr.Markdown('Upload a radiograph in Image analysis first.')
        with gr.Row():
            lab_orig = gr.Image(label='Original radiograph (224 × 224)',interactive=False,height=250,format='png')
            lab_changed = gr.Image(label='Perturbed radiograph (224 × 224)',interactive=False,height=250,format='png')
        with gr.Row():
            lab_mask = gr.Image(label='Original reference mask',interactive=False,height=230,format='png')
            lab_changed_mask = gr.Image(label='Perturbed mask',interactive=False,height=230,format='png')
        gr.Markdown('**Research-only safeguard:** the original reference score-rule decision is retained. Perturbed threshold pass/fail is diagnostic of model behavior only; it never becomes an accepted classification. Upward crossings, class changes and increased top scores are flagged. A drop of at least 5 percentage points in the original-class score is a descriptive sensitivity flag, not a validated cutoff. Stable classes may still be wrong. Lung coefficients describe mixing, not causal importance. The ordinary prediction workflow is unchanged.')
        lab_table = gr.Dataframe(headers=['Architecture','Original top class','Perturbed top class','Class changed?','Original top score','Perturbed top score','Original-class score change (pp)','Original reference decision','Perturbed threshold (research only)','Original lung coefficient','Perturbed lung coefficient','Perturbed classification','Research warnings'],datatype=['str']*13,interactive=False,label='Paired model response — research only')
        lab_scores = gr.Dataframe(headers=['Architecture','Class','Original score','Perturbed score','Change (pp)'],datatype=['str']*5,interactive=False,label='All class scores')
        lab_cam_note = gr.Markdown('No Grad-CAM requested.')
        with gr.Row():
            lab_cam_a = gr.Image(label='Original global Grad-CAM',interactive=False,height=260,format='png')
            lab_cam_b = gr.Image(label='Perturbed global Grad-CAM',interactive=False,height=260,format='png')
        with gr.Row():
            lab_cam_c = gr.Image(label='Original lung Grad-CAM',interactive=False,height=260,format='png')
            lab_cam_d = gr.Image(label='Perturbed lung Grad-CAM',interactive=False,height=260,format='png')
        gr.Markdown('Single-image score differences are not accuracy, robustness F1 or proof of superiority. Grad-CAM highlights model activation, not verified pathology.')
    with gr.Tab('Research evidence'):
        gr.Markdown('''## Completed research and engineering checks
All figures below are historical research results, not scores measured on the uploaded image.

| Evaluation | Result |
|---|---:|
| Internal held-out test: MQ-LGNet macro F1 | 95.66% |
| Mean mask-perturbed macro F1 (MQ-LGNet) | 94.64% |
| Mean mask-perturbed macro F1 (fixed / adaptive) | 93.67% / 93.85% |
| Mean background-perturbed macro F1 (MQ-LGNet) | 56.71% |
| Mean background-perturbed macro F1 (fixed / adaptive) | 65.12% / 61.85% |
| Automatic mask pilot | 40 internal test images |
| Pilot mean Dice / IoU versus supplied masks | 82.08% / 70.06% |
| Pilot accuracy (supplied / generated) | 92.50% / 92.50% |
| Local warm CPU pipeline with explanation | 3.394 s (8 samples, 2 threads) |
| Local sampled peak process RAM | 1140.3 MiB |

### Limitations
The automatic mask pilot uses dataset-supplied references, not independent clinical annotations. The CPU benchmark excludes network, browser and server overhead. The classification research used one trained checkpoint per model on one dataset. External validation and multi-seed training remain pending. Background robustness is a known weakness. No causal claim about mask descriptors is established. This prototype is not clinically validated.''')
    with gr.Tab('How it works'):
        gr.Markdown('''## Prediction workflow
1. Upload an authorized frontal chest radiograph.
2. PSPNet generates a binary lung mask, or supply a matching mask manually.
3. MQ-LGNet extracts global and lung-guided features using a shared MobileNetV3 backbone.
4. The fusion gate uses image features and four mask geometry descriptors to mix representations.
5. The classifier returns four class scores. A provisional 80% threshold withholds predictions below that score. This is not an unknown-disease detector. Grad-CAM for the highest-scoring class is calculated only on request.

## Session and privacy
Automatic masks are cached only in the current Gradio session and keyed to the exact grayscale pixels and dimensions. A changed image invalidates the cache. Explicit generation makes a fresh mask. The shared inference queue processes one request at a time. The app has no custom permanent upload database. Gradio uses temporary files; periodic cleanup and session expiry are configured, not guaranteed immediate deletion. Do not upload identifiable patient data. Online deployment requires permission to distribute the model weights and verification of segmentation-model licensing.''')
    gr.Markdown('PulmoVision · FYDP research prototype · Version 3.4 · deployment release', elem_id='pv-footer')
    result_outputs = [status,scores,fusion,quality,out_mask,lung,global_cam,lung_cam]
    outputs = [state,preview,mask_status]+result_outputs
    queue_args = dict(concurrency_id='research_pipeline',concurrency_limit=1,api_visibility='private')
    generate.click(mask_preview,[image,manual,source,state],outputs,**queue_args)
    submit.click(classify,[model,image,manual,source,state],outputs,**queue_args)
    xai.click(explain,[model,image,manual,source,state],outputs,**queue_args)
    image.input(reset_image,[],[state,manual,preview,mask_status]+result_outputs,**queue_args)
    source.input(reset_source,[source],[manual,preview,mask_status]+result_outputs,**queue_args)
    manual.input(reset_manual,[],[preview,mask_status]+result_outputs,**queue_args)
    model.input(reset_model,[],result_outputs,**queue_args)
    compare.click(compare_models,[selected_models,image,manual,source,state],[state,preview,mask_status,comparison_table,comparison_status],**queue_args)
    for component in (image,manual,source,selected_models):
        component.input(lambda: ([], 'Inputs changed; run comparison again.'),[],[comparison_table,comparison_status],**queue_args)
    generate.click(lambda: ([], 'Mask preview refreshed; run comparison again.'),[],[comparison_table,comparison_status],**queue_args)
    clear.click(lambda: ([], 'Comparison cleared.'),[],[comparison_table,comparison_status],**queue_args)
    lab_outputs = [lab_status,lab_orig,lab_changed,lab_mask,lab_changed_mask,lab_table,lab_scores,lab_cam_note,lab_cam_a,lab_cam_b,lab_cam_c,lab_cam_d]
    lab_run.click(robustness_lab,[image,manual,source,state,lab_selected,condition,lab_explain],[state,preview,mask_status]+lab_outputs,**queue_args)
    for component in (image,manual,source,lab_selected,condition,lab_explain):
        component.input(lambda: blank_lab(),[],lab_outputs,**queue_args)
    generate.click(lambda: blank_lab(),[],lab_outputs,**queue_args)
    clear.click(lambda: blank_lab(),[],lab_outputs,**queue_args)
    clear.click(lambda: [None]+reset_image(),[],[image,state,manual,preview,mask_status]+result_outputs,**queue_args)

if __name__ == '__main__':
    demo.queue(default_concurrency_limit=1,max_size=8,api_open=False).launch(
        theme=gr.themes.Soft(primary_hue='teal',secondary_hue='slate'),css=CSS,
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        share=False,max_threads=4,state_session_capacity=16,max_file_size='10mb',
        show_error=False,enable_monitoring=False,ssr_mode=False)
