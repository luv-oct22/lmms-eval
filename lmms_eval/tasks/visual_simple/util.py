import base64
import datetime
import io
import json
import os
import string
from collections import defaultdict
from  typing import Dict
import pandas as pd
from loguru import logger as eval_logger
from PIL import Image
import re
def visual_cot_doc_to_visual(doc):
    visual_list = []

    # Load main images
    for idx, image in enumerate(doc["context_images"]):
        if idx >= 1:
            continue
        # Check if image is a string (file path) or already base64/PIL Image
        if isinstance(image, str):
            # If it's a file path, open it directly
            if os.path.exists(image):
                img = Image.open(image).convert("RGB")
            else:
                # Otherwise assume it's base64
                img = Image.open(io.BytesIO(base64.b64decode(image))).convert("RGB")
        elif isinstance(image, Image.Image):
            # Already a PIL Image
            img = image.convert("RGB")
        else:
            # Assume it's base64 bytes
            img = Image.open(io.BytesIO(base64.b64decode(image))).convert("RGB")
        visual_list.append(img)

    # Load option images if they exist
          # Choice images — separate columns, in A/B/C/D order
    for key in ["choice_A", "choice_B", "choice_C", "choice_D"]:
        if doc.get(key) is not None:
            visual_list.append(doc[key].convert("RGB"))


    return visual_list

def visual_cot_doc_to_text(doc, lmms_eval_specific_kwargs=None):

    # Add context about image structure
    return _build_prompt(doc)


def _fmt_number(v) -> str:
    """Format a numeric value to readable precision."""
    if isinstance(v, float):
        return f"{v:.4g}" if abs(v) < 1e4 else f"{v:.2e}"
    return str(v)


def _describe_initial_state(topic: str, state: Dict) -> str:
    """Generate a human-readable description of the initial state based on detected keys."""
    if not state:
        return ""

    # --- Spring-mass system (Kinematics from Spring) ---
    if "k" in state and "m_blue" in state and "v_blue" in state:
        lines = ["This is a spring-connected two-object system."]
        k = state.get("k", "")
        length = state.get("length", "")
        lines.append(f"- Spring: stiffness k = {k}, natural length = {length}")
        lines.append(f"- Blue object: mass = {state.get('m_blue')}, "
                      f"position = {state.get('x_blue')}, velocity = {state.get('v_blue')}")
        lines.append(f"- Red object: mass = {state.get('m_red')}, "
                      f"position = {state.get('x_red')}, velocity = {state.get('v_red')}")
        if "p" in state:
            lines.append(f"- System momentum = {state['p']}, total energy = {state.get('E_total')}")
        if state.get("red_on_track") or state.get("red_on_slope"):
            lines.append(f"- Red object is on a curved track (radius = {state.get('track_radius', 'N/A')})")
        return "\n".join(lines)

    # --- Simple harmonic / spring oscillation (Kinematics from Collision variant) ---
    if "A" in state and "omega" in state and "ball_positions" in state:
        lines = ["This is a spring-driven oscillation system."]
        lines.append(f"- Amplitude A = {_fmt_number(state['A'])} m, "
                      f"equilibrium length L0 = {_fmt_number(state['L0'])} m")
        lines.append(f"- Spring constant k = {_fmt_number(state['k'])} N/m, "
                      f"mass m = {_fmt_number(state['m'])} kg")
        lines.append(f"- Angular frequency omega = {_fmt_number(state['omega'])} rad/s, "
                      f"period T = {_fmt_number(state['T'])} s")
        return "\n".join(lines)

    # --- Bullet-block-plank (Work and Energy / Dynamics variant) ---
    if "m_bullet" in state and "v_bullet_0" in state:
        lines = ["This is a bullet-block-plank collision system."]
        lines.append(f"- Bullet: mass = {_fmt_number(state['m_bullet'])} kg, "
                      f"initial velocity = {_fmt_number(state['v_bullet_0'])} m/s, "
                      f"velocity after penetrating block = {_fmt_number(state.get('v_bullet_after', 0))} m/s")
        lines.append(f"- Block: mass = {_fmt_number(state['m_block'])} kg, "
                      f"velocity after impact = {_fmt_number(state.get('v_block_0', 0))} m/s")
        lines.append(f"- Plank: mass = {_fmt_number(state['m_plank'])} kg, "
                      f"length = {_fmt_number(state.get('L_plank', 0))} m")
        lines.append(f"- Friction: block-plank mu1 = {state.get('mu1')}, "
                      f"plank-ground mu2 = {state.get('mu2')}")
        lines.append("- Visual cue: the plank (or panel) is divided equally in length "
                      "by short vertical lines in the frame. The region marked with short "
                      "diagonal lines (hatching) represents a rough surface with friction, "
                      "while the unmarked region is smooth (frictionless).")
        return "\n".join(lines)

    # --- Block-plank dynamics (Dynamics / Kinematics from Collision) ---
    if "m_block" in state and "m_plank" in state:
        lines = ["This is a block-on-plank friction system."]
        lines.append(f"- Block: mass = {_fmt_number(state['m_block'])} kg"
                      + (f", width = {state['W_block']} m" if "W_block" in state else ""))
        lines.append(f"- Plank: mass = {_fmt_number(state['m_plank'])} kg"
                      + (f", length = {_fmt_number(state['L_plank'])} m" if "L_plank" in state else ""))
        lines.append(f"- Friction coefficients: block-plank mu1 = {state.get('mu1')}, "
                      f"plank-ground mu2 = {state.get('mu2')}")
        if "F" in state:
            lines.append(f"- Applied force F = {_fmt_number(state['F'])} N "
                          f"for duration t = {_fmt_number(state.get('t_F', 0))} s")
        lines.append("- Visual cue: the plank (or panel) is divided equally in length "
                      "by short vertical lines in the frame. The region marked with short "
                      "diagonal lines (hatching) represents a rough surface with friction, "
                      "while the unmarked region is smooth (frictionless).")
        return "\n".join(lines)

    # --- Two-ball collision (Kinematics from Collision) ---
    if "m_blue" in state and "m_red" in state and "vx_blue_init" in state:
        lines = ["This is a two-ball collision system."]
        lines.append(f"- Blue ball: mass = {_fmt_number(state['m_blue'])} kg, "
                      f"initial position x = {_fmt_number(state['x_blue_init'])} m, "
                      f"initial velocity vx = {_fmt_number(state['vx_blue_init'])} m/s")
        lines.append(f"- Red ball: mass = {_fmt_number(state['m_red'])} kg, "
                      f"initial position x = {_fmt_number(state['x_red_init'])} m, "
                      f"initial velocity vx = {_fmt_number(state['vx_red_init'])} m/s")
        lines.append(f"- Initial height y = {_fmt_number(state.get('y_init', 0))} m")
        return "\n".join(lines)

    # --- Ideal gas thermodynamics ---
    if "P_Pa" in state or "P_kPa" in state:
        lines = ["This is an ideal gas thermodynamic system at its initial state."]
        P = state.get("P_kPa", state.get("P_Pa", "N/A"))
        unit = "kPa" if "P_kPa" in state else "Pa"
        lines.append(f"- Pressure P = {_fmt_number(P)} {unit}")
        V = state.get("V_L", state.get("V_m3", "N/A"))
        vunit = "L" if "V_L" in state else "m³"
        lines.append(f"- Volume V = {_fmt_number(V)} {vunit}")
        lines.append(f"- Temperature T = {_fmt_number(state.get('T_K', 'N/A'))} K")
        return "\n".join(lines)

    # --- Energy tracking (Work and Energy / EM Induction from Thermodynamics) ---
    if "KE_J" in state and "PE_J" in state:
        lines = [f"This is the initial energy state of the {topic.lower()} system."]
        pos_key = next((k for k in ("y_m", "s_m") if k in state), None)
        vel_key = next((k for k in ("v_m_per_s", "v_m_s") if k in state), None)
        if pos_key:
            label = "height y" if pos_key == "y_m" else "displacement s"
            lines.append(f"- Initial {label} = {_fmt_number(state[pos_key])} m")
        if vel_key:
            lines.append(f"- Initial velocity = {_fmt_number(state[vel_key])} m/s")
        lines.append(f"- Kinetic energy KE = {_fmt_number(state['KE_J'])} J")
        lines.append(f"- Potential energy PE = {_fmt_number(state['PE_J'])} J")
        if "E_thermal_J" in state:
            lines.append(f"- Thermal energy dissipated = {_fmt_number(state['E_thermal_J'])} J")
        if "p" in state:
            lines.append(f"- Momentum p = {_fmt_number(state['p'])} kg·m/s")
        return "\n".join(lines)

    # --- Combined field (E + B + optional gravity) ---
    if "E_field_N_C" in state and "B_field_T" in state:
        charge_word = "positive" if state.get("charge_sign", 1) > 0 else "negative"
        qm = _fmt_number(state.get("q_over_m", 0))
        speed = _fmt_number(state.get("entry_speed_m_s", 0))

        lines = [f"A **{charge_word}** charged particle with |q/m| = {qm} C/kg "
                 f"enters the 2-D plane at speed {speed} m/s."]

        if "gravity_m_s2" in state:
            lines.append(f"- Gravity: g = {_fmt_number(state['gravity_m_s2'])} m/s² acts downward "
                         "throughout the plane.")

        E_mag = _fmt_number(state.get("E_field_N_C", 0))
        E_angle = _fmt_number(state.get("E_field_angle_deg", 0))
        E_region = state.get("E_field_region", "one half")
        lines.append(f"- Electric field region ({E_region}): uniform |E| = {E_mag} N/C "
                     f"directed at {E_angle}° from the +x axis. The E-field is shown as golden "
                     "arrows in the frames. In this region the particle experiences electric force "
                     "F_E = qE (direction depends on charge sign) plus gravity.")

        B_mag = _fmt_number(state.get("B_field_T", 0))
        B_dir = state.get("B_field_direction", "out of page")
        B_symbol = "⊙" if "out" in B_dir else "⊗"
        shape = state.get("B_region_shape", "rectangular")
        if shape == "rectangular":
            B_size = (f"{_fmt_number(state.get('B_region_width_m', 0))} × "
                      f"{_fmt_number(state.get('B_region_height_m', 0))} m")
        else:
            B_size = f"radius = {_fmt_number(state.get('B_region_radius_m', 0))} m"

        if "out" in B_dir:
            curve_hint = ("For B out of page (⊙): a positive charge moving right curves "
                          "downward (F = qv×B); a negative charge curves upward.")
        else:
            curve_hint = ("For B into page (⊗): a positive charge moving right curves "
                          "upward (F = qv×B); a negative charge curves downward.")

        lines.append(f"- Magnetic field region ({shape}, {B_size}): uniform |B| = {B_mag} T, "
                     f"directed {B_dir} ({B_symbol}). Shown as dots or crosses in the frames. "
                     "The Lorentz force F_B = qv×B curves the trajectory (no work done, speed "
                     f"stays constant), while gravity still pulls the particle downward. {curve_hint} "
                     "Adjust for the actual velocity direction at each boundary crossing.")

        lines.append("- Free space (outside both regions): only gravity acts; the particle "
                     "follows a parabolic (projectile) path.")

        lines.append("\nKey physics to apply:\n"
                     "1. Velocity is continuous across region boundaries but forces change abruptly.\n"
                     "2. In E-field region: a = qE/m + g (vector sum).\n"
                     "3. In B-field region: circular arcs with r = mv/(|q|B), plus downward gravity drift.\n"
                     "4. In free space: purely parabolic motion under gravity.")
        return "\n".join(lines)

    # --- Point charge / Coulomb field (Electrostatic from new) ---
    if "q_sign" in state or "point_charge" in state:
        lines = ["This is a charged particle moving in an electrostatic field."]
        q_sign = "positive" if state.get("q_sign", 1) > 0 else "negative"
        lines.append(f"- Test particle: {q_sign} charge, "
                      f"charge-to-mass ratio |q/m| = {_fmt_number(state.get('q_over_m', 0))} C/kg")
        lines.append(f"- Initial speed = {_fmt_number(state.get('v0', 0))} m/s, "
                      f"initial angle = {_fmt_number(state.get('theta0', 0))} rad")
        sp = state.get("start_pos", [])
        if sp:
            lines.append(f"- Starting position: ({_fmt_number(sp[0])}, {_fmt_number(sp[1])}) m")
        pc = state.get("point_charge", {})
        if pc:
            Q_sign = "positive" if pc.get("Q_sign", 1) > 0 else "negative"
            lines.append(f"- Source: {Q_sign} point charge, "
                          f"|Q| = {_fmt_number(pc.get('Q_nC', 0))} nC "
                          f"at ({_fmt_number(pc['center'][0])}, {_fmt_number(pc['center'][1])}) m")
        return "\n".join(lines)

    # --- Particle trajectory in magnetic field (Magnetic / Combined from new) ---
    if "vx" in state and "vy" in state and "arc_len" in state:
        lines = ["This is a charged particle moving in a magnetic field."]
        lines.append(f"- Initial position: ({_fmt_number(state.get('x', 0))}, "
                      f"{_fmt_number(state.get('y', 0))}) m")
        lines.append(f"- Initial velocity: vx = {_fmt_number(state['vx'])} m/s, "
                      f"vy = {_fmt_number(state['vy'])} m/s "
                      f"(speed = {_fmt_number(state.get('speed', 0))} m/s)")
        return "\n".join(lines)

    # --- Fallback: list all numeric fields ---
    lines = [f"Initial physical parameters of this {topic.lower()} system:"]
    for k, v in state.items():
        if k in ("scene_id", "frame", "type", "variants", "choices",
                 "scale_factors", "correct_answer"):
            continue
        if isinstance(v, (int, float)):
            lines.append(f"- {k} = {_fmt_number(v)}")
        elif isinstance(v, str) and any(c.isdigit() for c in v):
            lines.append(f"- {k} = {v}")
    return "\n".join(lines) if len(lines) > 1 else ""


def _build_prompt(question) -> str:
    """Build the text prompt incorporating topic context and initial state."""
    topic = question.get("topic", "Physics")
    instructions = question.get("instructions", "")
    question_text = question.get("question", "")
    n_ctx = len(question.get("context_images", [])) - 2

    # Format initial state if available
    initial_state = question.get("initial_state")
    state_block = ""
    if initial_state:
        initial_state = json.loads(initial_state)
        desc = _describe_initial_state(topic, initial_state)
        if desc:
            state_block = f"""
**Initial State (Frame 0) — Quantitative Reference:**
{desc}

Use these numerical values to verify which choice image is physically consistent
with the expected evolution of the system. Pay attention to how positions, velocities,
and energy quantities should change according to the governing physical laws.
"""

    prompt = f"""You are a physics expert analyzing a sequence of simulation frames.
The physics topic is **{topic}**.

{instructions}

{question_text}
{state_block}
**Context Images:**
You will see {n_ctx} sequential frame(s) showing the system's state at different stages.
One frame is hidden — you must predict what it looks like.

**Your Task:**
1. Read the initial state values and the context frames carefully.
2. Reason step-by-step about how the physical system evolves over time,
   applying the relevant laws of {topic.lower()}.
3. Compare the 4 choice images (A–D) against your prediction.
4. Select the one choice that is physically consistent with the observed sequence.

**Answer Format:**
ANSWER: [A/B/C/D]
REASONING: [Your step-by-step explanation, referencing the initial state values
and physical laws that led to your conclusion]
"""
    context_text = "Here are the context images:\n"
    for i in range(n_ctx):
        context_text += f"<image {i + 1}>\n"

    offset = n_ctx

    choice_text = "Here are the choices:\n"
    for j, label in enumerate(["A", "B", "C", "D"]):
          choice_text += f"(Option {label}) <image {offset + j + 1}>\n"

    
    prompt = prompt + context_text + choice_text
    return prompt


def parse_response(response_text: str) -> tuple:
    answer_match = re.search(r"ANSWER:\s*([A-D])", response_text, re.IGNORECASE)
    reasoning_match = re.search(r"REASONING:\s*(.+)", response_text, re.IGNORECASE | re.DOTALL)

    if answer_match:
        answer = answer_match.group(1).upper()
    else:
        letter_match = re.search(r"\b([A-D])\b", response_text)
        answer = letter_match.group(1).upper() if letter_match else "UNKNOWN"

    reasoning = reasoning_match.group(1).strip() if reasoning_match else response_text

    confidence_match = re.search(r"confidence[:\s]+(\d+)%", response_text, re.IGNORECASE)
    confidence = float(confidence_match.group(1)) / 100 if confidence_match else None

    return answer, reasoning, confidence


def visual_cot_process_results(doc, results):

    pred = results[0]

    pred_ans, reasoning, confidence = parse_response(pred)

    gt_ans = doc['correct_answer']
    score = 1.0 if pred_ans == gt_ans else 0.0

    category = doc['topic']

    data_dict =  {"scene_id": doc['scene_id'], "topic": category, "score": score, "reasoning": reasoning, "confidence":confidence}

    return {
        "visual_cot_accuracy": data_dict
    }


def _get_model_name() -> str:
    """Extract model name from CLI args."""
    import sys
    args = sys.argv
    for i, arg in enumerate(args):
        if arg == "--model_args" and i + 1 < len(args):
            for part in args[i + 1].split(","):
                if part.startswith("pretrained="):
                    return part.split("=", 1)[1].replace("/", "__")
        if arg == "--model" and i + 1 < len(args):
            model = args[i + 1]
    return model if "model" in dir() else "unknown_model"


def visual_cot_aggregate_results(results):

    category2score = defaultdict(dict)

    for result in results:
        category = result['topic']
        score = result['score']
        qid = result['scene_id']

        category2score[category][qid] = score

    model_name = _get_model_name()
    topic_results = {"model": model_name}
    total_correct = 0
    total_count = 0
    for category, scores in sorted(category2score.items()):
        correct = sum(scores.values())
        count = len(scores)
        acc = correct / count if count > 0 else 0
        topic_results[category] = {
            "accuracy": acc,
            "correct": int(correct),
            "total": count,
        }
        eval_logger.info(f"{category}: {acc:.4f} ({int(correct)}/{count})")
        total_correct += correct
        total_count += count

    overall = total_correct / total_count if total_count > 0 else 0
    topic_results["Overall"] = {
        "accuracy": overall,
        "correct": int(total_correct),
        "total": total_count,
    }
    eval_logger.info(f"Overall: {overall:.4f} ({int(total_correct)}/{total_count})")

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"visual_cot_topic_results_{model_name}_{timestamp}.json"
    with open(output_file, "w") as f:
        json.dump(topic_results, f, indent=2)
    eval_logger.info(f"Per-topic results saved to {output_file}")

    return overall
        