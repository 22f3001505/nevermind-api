# Never Mind API

[![Quiz API](https://github.com/22f3001505/nevermind-api/actions/workflows/quiz.yml/badge.svg)](https://github.com/22f3001505/nevermind-api/actions/workflows/quiz.yml)

This Django REST API turns a skills quiz into ranked IT roles and a learning roadmap. The [React client](https://github.com/22f3001505/nevermind) displays the results. [See a real quiz result](https://github.com/22f3001505/nevermind#quiz-result) or follow a request through the backend below. The hosted API is offline. Use the local setup for interactive testing.

## Follow a quiz submission

1. `GET /api/quiz/questions/` returns questions and answer choices. The server keeps the scoring weights.
2. `POST /api/quiz/submit/` accepts an `answers` array with 10 to 20 distinct questions. Each answer pairs a `question_id` from 1 to 20 with a zero-based `selected_option` from 0 to 3. The [serializer](prediction/serializers.py) rejects duplicates and invalid ranges before inference.
3. The [skill engine](utils/skill_engine.py) converts the selections into normalized scores. The [predictor](ml_models/predict.py) ranks careers and the [rules](utils/rule_engine.py) refine the top three.
4. The [submission handler](prediction/views.py) saves the attempt and returns the skills, rankings, insight and [roadmap](utils/roadmap_engine.py) for the leading role.

The training data is [synthetic](datasets/generate_data.py). The rankings are suggestions for exploring careers. Scores do not estimate a person's odds of getting a job.

## Run locally

Use Python 3.12 and a virtual environment. From the repository root on macOS or Linux, run the following commands.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python manage.py test prediction.tests
python manage.py migrate
python manage.py runserver 127.0.0.1:8000
```

The default local configuration uses SQLite. Open [the questions endpoint](http://127.0.0.1:8000/api/quiz/questions/) or request it in a second terminal.

```sh
curl -fsS http://127.0.0.1:8000/api/quiz/questions/
```

## Check the validation boundary

Nine distinct answers and one duplicate would give a request ten entries. The API still rejects it with HTTP 400. The [regression tests](prediction/tests.py) cover this case, short quizzes, valid lengths and out-of-range values. They exercise input validation independently of the trained model.

The endpoint tests also verify that scoring weights stay out of the question response, invalid submissions create no records and the returned roadmap matches the saved career. The successful submission test uses fixed model responses so it exercises scoring, ranking rules and storage without depending on a particular model version.

See the [route list](prediction/urls.py) for career details, quiz history, authentication and topic progress.
