# Salary prediction

This project predicts the salary for a job posting. It learns from 1 million postings where we know the salary, then predicts the salary for another 1 million where we don't.

It's a portfolio project for learning and practice. Please don't use it to set or judge real salaries, because [the data doesn't look real](#how-close-is-this-to-reality).

**The short version:** the best model's predictions are off by about 15 on average, where the average salary is 116. The data doesn't say what the units are, but they're probably thousands.

## What I did

I started this in 2019 and got as far as exploring the data. I came back in 2026 and finished it with help from Claude, an AI assistant, which wrote the modelling code.

1. **Cleaned the data.** I removed 5 postings with a salary of zero.
2. **Looked for what affects salary.** Job type, experience, distance from the city, industry and education all make a difference. The company makes almost none, so I left it out.
3. **Compared four ways to predict salary.** One is a simple starting point: guess the average salary for the industry. The other three are standard machine learning models.
4. **Used the best one** to predict the 1 million unknown salaries.

In the 2019 exploration I also removed 7,117 very high salaries. The final models keep them, because nearly all belong to senior jobs, so they don't look like mistakes.

## How well it works

I tested each model on postings it hadn't seen. The score is mean squared error, which punishes big misses more than small ones. Lower is better.

| Model | Score |
|---|---|
| **Gradient boosting (the one I used)** | **357** |
| Random forest | 377 |
| Linear regression | 384 |
| Guessing the industry average | 1,367 |

The project set two targets: below 360 for an entry-level data scientist, and below 320 for a senior one. This meets the first but not the second.

## How close is this to reality?

The model fits this data about as well as anything could. But the data itself looks computer-generated:

- there are as many chief executives as janitors
- janitors have as much experience as chief executives, on average
- which company you work for makes almost no difference to pay

Real job markets don't work like that. So the project shows the method works, but not that it would predict real salaries.

You probably can't reach the senior target with this data either. Postings with identical details often have different salaries, and nothing in the data explains why. The model's error is already about the same size as those differences.

To make this useful in real life, start with real job postings that include location, date, company size and skills.

## Run it yourself

You'll need [uv](https://docs.astral.sh/uv/), a tool that installs Python and the libraries this project uses. From the project folder, run:

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
```

Next, add the data. It isn't stored here, so put these three files in a folder called `data`:

- `train_features.csv`: details of each job posting
- `train_salaries.csv`: the salary for each of those postings
- `test_features.csv`: the postings to predict salaries for

If you don't have them, you can make some pretend data to check everything runs. Ignore the scores it gives you.

```bash
.venv/bin/python make_synthetic_data.py
```

Then run the model. It takes about a minute with the full data.

```bash
.venv/bin/python salary_model.py
```

You'll find the predictions in `output/test_salaries.csv`, along with the scores and a chart of what affects salary most.

## What's in here

- `Salary Prediction Project.ipynb`: the full walkthrough, with charts. **Start here.**
- `salary_model.py`: the code that trains the models and makes the predictions
- `make_synthetic_data.py`: makes the pretend data
- `requirements.txt`: the libraries you need

The charts in the notebook are from 2019. The modelling section has no saved results, so run it to see them.
