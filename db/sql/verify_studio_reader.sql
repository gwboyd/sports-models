-- Run once as the operator and again as the actual read login between updates.
-- Compare every count. A game can be in the latest slate without a result.
select 'nfl' as league,
       (select count(*) from sports_models.nfl_expected_points_picks) as all_picks,
       (select count(*) from sports_models.nfl_expected_points_results) as all_results,
       count(*) as view_picks, count(p.game_id) as visible_picks, count(r.game_id) as visible_results
from sports_models.nfl_expected_points_latest_picks v
left join sports_models.nfl_expected_points_picks p using (year_week, game_id)
left join sports_models.nfl_expected_points_results r using (year_week, game_id)
union all
select 'cfb',
       (select count(*) from sports_models.cfb_expected_points_picks),
       (select count(*) from sports_models.cfb_expected_points_results),
       count(*), count(p.game_id), count(r.game_id)
from sports_models.cfb_expected_points_latest_picks v
left join sports_models.cfb_expected_points_picks p using (year_week, game_id)
left join sports_models.cfb_expected_points_results r using (year_week, game_id)
order by league;
