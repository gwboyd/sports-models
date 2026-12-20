-- Optional backend-only permissions, after 001. Review existing memberships
-- before applying. Grant each NOLOGIN group to a different private login.
begin;

do $roles$
begin
    if not exists (select from pg_roles where rolname = 'sports_studio_reader') then
        create role sports_studio_reader nologin;
    end if;
    if not exists (select from pg_roles where rolname = 'sports_studio_publisher') then
        create role sports_studio_publisher nologin;
    end if;
    if exists (
        select from pg_roles
        where rolname in ('sports_studio_reader', 'sports_studio_publisher')
          and (rolcanlogin or rolbypassrls or rolsuper or rolcreaterole or rolcreatedb or rolreplication)
    ) then
        raise exception 'Unexpected privileges on a Studio group role';
    end if;
end
$roles$;

grant usage on schema sports_models to sports_studio_reader, sports_studio_publisher;
grant select on sports_models.nfl_expected_points_latest_picks,
                sports_models.cfb_expected_points_latest_picks to sports_studio_reader;

-- Both roles need to see base rows even when the view runs as its owner.
-- Only the publisher can upsert. Neither role can delete records.
do $policies$
declare
    target regclass;
begin
    foreach target in array array[
        'sports_models.nfl_expected_points_picks'::regclass,
        'sports_models.cfb_expected_points_picks'::regclass,
        'sports_models.nfl_expected_points_results'::regclass,
        'sports_models.cfb_expected_points_results'::regclass
    ] loop
        execute format('grant select on %s to sports_studio_reader, sports_studio_publisher', target);
        execute format('grant insert, update on %s to sports_studio_publisher', target);
        execute format('drop policy if exists studio_read on %s', target);
        execute format('create policy studio_read on %s for select to sports_studio_reader, sports_studio_publisher using (true)', target);
        execute format('drop policy if exists studio_upsert on %s', target);
        execute format('create policy studio_upsert on %s for all to sports_studio_publisher using (true) with check (true)', target);
    end loop;

    foreach target in array array[
        'sports_models.nfl_expected_points_pick_updates'::regclass,
        'sports_models.cfb_expected_points_pick_updates'::regclass,
        'sports_models.studio_publications'::regclass
    ] loop
        execute format('grant select, insert on %s to sports_studio_publisher', target);
        execute format('drop policy if exists studio_history_read on %s', target);
        execute format('create policy studio_history_read on %s for select to sports_studio_publisher using (true)', target);
        execute format('drop policy if exists studio_history_insert on %s', target);
        execute format('create policy studio_history_insert on %s for insert to sports_studio_publisher with check (true)', target);
    end loop;
end
$policies$;

grant usage on sequence sports_models.nfl_expected_points_pick_updates_id_seq,
                        sports_models.cfb_expected_points_pick_updates_id_seq to sports_studio_publisher;

-- Row locking requires UPDATE privilege. The singleton must always be true.
-- Only the release operator may change the owner, selected SHA or recipe.
grant select, update (singleton) on sports_models.football_training_owner to sports_studio_publisher;
drop policy if exists studio_control_read on sports_models.football_training_owner;
create policy studio_control_read on sports_models.football_training_owner
    for select to sports_studio_publisher using (true);
drop policy if exists studio_control_lock on sports_models.football_training_owner;
create policy studio_control_lock on sports_models.football_training_owner
    for update to sports_studio_publisher using (singleton) with check (singleton);

grant select, update (first_pick_at) on sports_models.model_releases to sports_studio_publisher;
drop policy if exists studio_release_read on sports_models.model_releases;
create policy studio_release_read on sports_models.model_releases
    for select to sports_studio_publisher using (true);
drop policy if exists studio_release_activate on sports_models.model_releases;
create policy studio_release_activate on sports_models.model_releases
    for update to sports_studio_publisher using (true) with check (true);

commit;
