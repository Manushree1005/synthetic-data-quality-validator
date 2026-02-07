def final_score(stat_score, ml_score, privacy_score):
    score = (
        0.4 * stat_score +
        0.4 * ml_score +
        0.2 * (1 - privacy_score)
    )
    return round(score * 100, 2)
