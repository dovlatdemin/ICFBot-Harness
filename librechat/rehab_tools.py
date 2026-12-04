"""Local MCP tools for documenting rehabilitation scores."""

import argparse
from typing import Annotated, Any

from mcp.server.fastmcp import FastMCP
from pydantic import Field, StrictBool, StrictInt

SSE_PORT = 18766
SSE_URL = f"http://127.0.0.1:{SSE_PORT}/sse"
mcp = FastMCP("ICFBot Rehab Scales", host="127.0.0.1", port=SSE_PORT)

MRS_SOURCE = "https://pubmed.ncbi.nlm.nih.gov/21680905/"
RMI_SOURCE = "https://www.medicaljournals.se/jrm/content/html/10.2340/16501977-0249"
SHRM_SOURCE = "https://publication.pravo.gov.ru/Document/View/0001202009250036"

MRS_QUESTIONS = {
    "alive": "Пациент жив на дату оценки?",
    "live_alone": "Может ли пациент при необходимости жить один без помощи другого человека: мыться, пользоваться туалетом, покупать продукты, обеспечивать себя едой и распоряжаться деньгами?",
    "usual_activities": "Может ли пациент выполнять все занятия, которыми занимался до инсульта, пусть медленнее или в меньшем объёме?",
    "back_to_baseline": "Полностью ли пациент вернулся к состоянию до инсульта?",
    "walk_between_rooms": "Может ли пациент перейти из одной комнаты в другую без помощи другого человека?",
    "sit_up_in_bed": "Может ли пациент самостоятельно сесть в кровати?",
}
# Each answer determines the next question or the final grade.
MRS_BRANCHES = {
    "alive": ("live_alone", 6),
    "live_alone": ("usual_activities", "walk_between_rooms"),
    "usual_activities": ("back_to_baseline", 2),
    "back_to_baseline": (0, 1),
    "walk_between_rooms": (3, "sit_up_in_bed"),
    "sit_up_in_bed": (4, 5),
}
MRS_GRADES = (
    "Симптомов нет.",
    "Симптомы есть, привычные занятия доступны.",
    "Часть прежних занятий недоступна, с личными делами справляется самостоятельно.",
    "Требуется некоторая помощь, ходит без помощи другого человека.",
    "Требуется помощь при ходьбе и удовлетворении основных повседневных потребностей.",
    "Тяжёлая зависимость от помощи и постоянного ухода.",
    "Смерть.",
)

RMI_ITEMS = (
    "Самостоятельно поворачивается в постели со спины на бок.",
    "Самостоятельно садится на край кровати из положения лёжа.",
    "Сидит на краю кровати 10 секунд без опоры руками.",
    "Встаёт со стула менее чем за 15 секунд и стоит 15 секунд. При необходимости можно опираться на руки или использовать вспомогательное средство.",
    "По наблюдению стоит 10 секунд без опоры.",
    "Пересаживается с кровати на стул и обратно без помощи.",
    "Проходит 10 м в помещении без страховки другого человека. При необходимости использует вспомогательное средство.",
    "Преодолевает лестничный пролёт без посторонней помощи.",
    "Ходит по ровному тротуару без посторонней помощи.",
    "Проходит 10 м в помещении без ортеза, вспомогательного средства и страховки.",
    "Проходит 5 м, поднимает предмет с пола и возвращается.",
    "Ходит по неровной поверхности на улице без посторонней помощи.",
    "Входит в ванну или душ, моется и выходит без наблюдения.",
    "Поднимается и спускается на четыре ступеньки без перил и чужой помощи. При необходимости использует вспомогательное средство.",
    "Преодолевает 10 м за 4 секунды бегом или быстрой ходьбой без хромоты.",
)
SHRM_GRADES = (
    "Функционирование сохранено.",
    "Есть симптомы, прежняя активность сохранена.",
    "Лёгкие ограничения.",
    "Умеренные ограничения.",
    "Выраженные ограничения.",
    "Тяжёлые ограничения.",
    "Крайне тяжёлые ограничения.",
)

Grade = Annotated[StrictInt, Field(ge=0, le=6)]
RivermeadAnswers = Annotated[list[StrictBool | None], Field(min_length=15, max_length=15)]


@mcp.tool()
def list_rehab_scales() -> dict[str, Any]:
    """Return the local catalogue, Russian questions and sources for mRS, RMI and CNS ШРМ."""
    return {
        "mrs": {
            "title": "Модифицированная шкала Рэнкина (mRS)",
            "source": MRS_SOURCE,
            "questions": MRS_QUESTIONS,
            "branches": MRS_BRANCHES,
        },
        "rmi": {
            "title": "Индекс мобильности Ривермид (RMI)",
            "source": RMI_SOURCE,
            "items": RMI_ITEMS,
        },
        "shrm": {
            "title": "Шкала реабилитационной маршрутизации (ШРМ, ЦНС)",
            "source": SHRM_SOURCE,
            "grades": SHRM_GRADES,
        },
    }


@mcp.tool()
def score_mrs(
    alive: Annotated[StrictBool | None, Field(description="Patient is alive at assessment")] = None,
    live_alone: Annotated[StrictBool | None, Field(description="Can live alone without another person's help, including bathing, toileting, shopping, meals and finances")] = None,
    usual_activities: Annotated[StrictBool | None, Field(description="Can do all activities from before the stroke, even if slower or less")] = None,
    back_to_baseline: Annotated[StrictBool | None, Field(description="Completely back to the pre-stroke state")] = None,
    walk_between_rooms: Annotated[StrictBool | None, Field(description="Can walk between rooms without another person's help")] = None,
    sit_up_in_bed: Annotated[StrictBool | None, Field(description="Can sit up in bed without help")] = None,
    reported_score: Grade | None = None,
) -> dict[str, Any]:
    """Score mRS with the Bruno 2011 post-stroke questionnaire, or explain an explicitly reported score."""
    if reported_score is not None:
        return {
            "status": "ok", "score": reported_score, "maximum": 6, "basis": "reported",
            "description": MRS_GRADES[reported_score], "source": MRS_SOURCE,
        }

    answers = {
        "alive": alive,
        "live_alone": live_alone,
        "usual_activities": usual_activities,
        "back_to_baseline": back_to_baseline,
        "walk_between_rooms": walk_between_rooms,
        "sit_up_in_bed": sit_up_in_bed,
    }
    next_step = "alive"
    while isinstance(next_step, str):
        answer = answers[next_step]
        if answer is None:
            return {"status": "incomplete", "questions": [MRS_QUESTIONS[next_step]]}
        yes, no = MRS_BRANCHES[next_step]
        next_step = yes if answer else no

    return {
        "status": "ok", "score": next_step, "maximum": 6, "basis": "questionnaire",
        "description": MRS_GRADES[next_step], "source": MRS_SOURCE,
    }


@mcp.tool()
def score_rmi(answers: RivermeadAnswers) -> dict[str, Any]:
    """Score RMI from items 1–15 in catalogue order. Pass true/false for known items and null for unknown items. Item 5 is observed."""
    missing = [
        f"{index}. {question}"
        for index, (answer, question) in enumerate(zip(answers, RMI_ITEMS), start=1)
        if answer is None
    ]
    if missing:
        return {"status": "incomplete", "questions": missing}

    score = sum(answer is True for answer in answers)
    return {
        "status": "ok", "score": score, "maximum": 15, "basis": "questionnaire",
        "description": f"Самостоятельно выполнено {score} из 15 пунктов.",
        "source": RMI_SOURCE,
    }


@mcp.tool()
def explain_shrm(grade: Grade) -> dict[str, Any]:
    """Explain a grade the clinician has confirmed against the adult CNS column of order No. 788н, appendix 1. Never derive a grade from mRS or RMI."""
    return {
        "status": "ok", "score": grade, "maximum": 6, "basis": "confirmed",
        "description": SHRM_GRADES[grade], "source": SHRM_SOURCE,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport", choices=("stdio", "sse"), default="stdio")
    mcp.run(transport=parser.parse_args().transport)
