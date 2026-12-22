# 💷 Salary prediction

This project predicts the salary for a job posting. It learns from 1 million postings where we know the salary, then predicts another 1 million where we don't.

- 🎯 **How accurate is it?** Predictions are off by about 15 on average, where the average salary is 116 (probably in thousands).
- 🎓 **What's it for?** Learning and practice. Please don't use it for real pay decisions, because [the data doesn't look real](#-how-close-is-this-to-reality).
- 👉 **Where do I start?** Open `Salary Prediction Project.ipynb`.

## 🛠️ What I did

I explored the data in 2019, then came back in 2026 and finished the project with help from Claude, an AI assistant, which wrote the modelling code.

1. 🧹 **Cleaned the data.** I removed 5 postings with a salary of zero.
2. 🔍 **Looked for what affects salary.** Job type matters most, then experience, distance from the city, industry and education. Company makes almost no difference, so I left it out.
3. ⚖️ **Compared four ways to predict salary.** One just guesses the industry average. The other three are standard machine learning models.
4. 🔮 **Used the best one** to predict the 1 million unknown salaries.

The 2019 exploration also removed 7,117 very high salaries. The final models keep them, because nearly all belong to senior jobs.

## 📊 How well it works

I tested each model on postings it hadn't seen. The score is mean squared error, which punishes big misses more than small ones. Lower is better.

| Model | Score |
|---|---|
| 🏆 **Gradient boosting (the one I used)** | **357** |
| Random forest | 377 |
| Linear regression | 384 |
| Guessing the industry average | 1,367 |

- ✅ **Entry-level target (below 360):** met
- ❌ **Senior target (below 320):** not met

## 🌍 How close is this to reality?

The model fits this data about as well as anything could. But the data itself looks computer-generated:

- there are as many chief executives as janitors
- both have the same experience, on average
- the company you work for barely affects your pay

So this shows the method works, not that it would predict real salaries. For that, you'd need real job postings, with details like location, date and skills.

## 🚀 Run it yourself

**1. Set up.** You'll need [uv](https://docs.astral.sh/uv/), a tool that installs Python and the libraries. From the project folder, run:

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
```

**2. Add the data.** It isn't stored here. Put these files in a folder called `data`:

- `train_features.csv`: details of each job posting
- `train_salaries.csv`: the salary for each of those postings
- `test_features.csv`: the postings to predict salaries for

Don't have them? Make some pretend data to check everything runs, and ignore the scores it gives you:

```bash
.venv/bin/python make_synthetic_data.py
```

**3. Run the model.** It takes about a minute with the full data.

```bash
.venv/bin/python salary_model.py
```

Your predictions will be in `output/test_salaries.csv`, next to the scores and a chart of what affects salary most.

## 📁 What's in here

| File | What it does |
|---|---|
| 📓 `Salary Prediction Project.ipynb` | The full walkthrough. The charts are from 2019; run it to see the model results |
| 🤖 `salary_model.py` | Trains the models and makes the predictions |
| 🧪 `make_synthetic_data.py` | Makes the pretend data |
| 📦 `requirements.txt` | Lists the libraries you need |
