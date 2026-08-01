# install.packages("arules")
library(arules)
library(dplyr)
library(tidyr)

data(IncomeESL)
View(IncomeESL)

income_levels <- c("[0,10)", "[10,15)", "[15,20)", "[20,25)",
                  "[25,30)", "[30,40)", "[40,50)", "[50,75)", "75+")

result <- IncomeESL %>%
  filter(!is.na(income)) %>%                              # drop rows with no income recorded
  mutate(income = factor(income, levels = income_levels)) %>%  # lock in column order
  count(sex, age, education, income, name = "n") %>%      # tally each income per group
  pivot_wider(
    names_from   = income,
    values_from  = n,
    values_fill  = 0,        # groups missing an income bracket -> 0, not NA
    names_expand = TRUE      # guarantees all 9 levels appear as columns
  ) %>%
  arrange(sex, age, education)

# view the data grouped by age, sex and education level
View(result)

# write transformed data to a csv file
write.csv(result, "~/data/IncomeESLgrouped.csv")




