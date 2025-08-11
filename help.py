data = [
        {
            "groupSubjectCode": "INF-556-01",
            "subjectName": "SIMULACIÓN DE SISTEMAS",
            "semester": 11,
            "credits": 3,
            "scheduleText": "L 18:00 - 20:00 (202102) MI 20:00 - 22:00 (200UNPHU VIRTUAL) ",
            "teacher": " AMBIORIX LIRIANO",
            "observation": "EC"
        },
        {
            "groupSubjectCode": "ING-224-04",
            "subjectName": "DIBUJO I",
            "semester": 3,
            "credits": 4,
            "scheduleText": "M 7:00 - 10:00 (202211) J 7:00 - 10:00 (202218) ",
            "teacher": " MARIA BETANIA ROQUE",
            "observation": "EC"
        },
        {
            "groupSubjectCode": "MAT-550-01",
            "subjectName": "TEORÍA DE OPTIMIZACIÓN",
            "semester": 10,
            "credits": 3,
            "scheduleText": "S 14:00 - 16:00 (202213) L 20:00 - 22:00 (202215) ",
            "teacher": " FRANCIS ALCADIO MORA",
            "observation": "EC"
        },
        {
            "groupSubjectCode": "INF-555-01",
            "subjectName": "CIRCUITOS LÓGICOS",
            "semester": 12,
            "credits": 2,
            "scheduleText": "V 18:00 - 20:00 (202101) ",
            "teacher": " ROBIN PEÑA",
            "observation": "EC"
        },
        {
            "groupSubjectCode": "INF-902-01",
            "subjectName": "PASANTIA FINAL",
            "semester": 12,
            "credits": 4,
            "scheduleText": "L 7:00 - 14:00 (202109) ",
            "teacher": " HÉCTOR  ANTONIO SANTILLAN",
            "observation": "EC"
        }
    ]

historial_materias = []
for i in data:
    historial_materias.append(
        {"subject__name": i["subjectName"], "teacher__name": i["teacher"]}
    )

print(historial_materias)