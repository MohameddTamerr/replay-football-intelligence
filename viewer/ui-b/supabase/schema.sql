-- RE:PLAY demo: clubs, profiles, access requests.
-- Run once in the Supabase SQL editor. RLS is on for every table.

create extension if not exists pgcrypto;

create table if not exists public.clubs (
  id uuid primary key default gen_random_uuid(),
  name text not null,
  name_ar text,
  created_at timestamptz not null default now()
);

create table if not exists public.profiles (
  id uuid primary key references auth.users(id) on delete cascade,
  email text not null,
  full_name text,
  role text not null default 'club' check (role in ('admin','club','coach','analyst','player')),
  status text not null default 'pending' check (status in ('pending','approved','rejected')),
  club_id uuid references public.clubs(id) on delete set null,
  created_at timestamptz not null default now()
);

create table if not exists public.application_requests (
  id uuid primary key default gen_random_uuid(),
  user_id uuid references auth.users(id) on delete cascade,
  email text not null,
  full_name text not null,
  club_name text not null,
  role_requested text not null default 'club',
  reason text,
  status text not null default 'pending' check (status in ('pending','approved','rejected')),
  reviewed_by uuid references auth.users(id),
  reviewed_at timestamptz,
  created_at timestamptz not null default now()
);

create index if not exists application_requests_status_idx
  on public.application_requests (status, created_at desc);

-- helpers run as the definer so policies never recurse into their own table
create or replace function public.is_admin() returns boolean
language sql stable security definer set search_path = public as $$
  select exists (
    select 1 from public.profiles p
    where p.id = auth.uid() and p.role = 'admin' and p.status = 'approved'
  );
$$;

create or replace function public.my_club_id() returns uuid
language sql stable security definer set search_path = public as $$
  select p.club_id from public.profiles p where p.id = auth.uid();
$$;

alter table public.clubs enable row level security;
alter table public.profiles enable row level security;
alter table public.application_requests enable row level security;

-- clubs: a member reads their own club, the admin reads every club
drop policy if exists clubs_read_own_or_admin on public.clubs;
create policy clubs_read_own_or_admin on public.clubs for select to authenticated
  using (public.is_admin() or id = public.my_club_id());

drop policy if exists clubs_admin_write on public.clubs;
create policy clubs_admin_write on public.clubs for insert to authenticated
  with check (public.is_admin());

-- profiles: own row or admin; only the admin may change someone else's
drop policy if exists profiles_read_own_or_admin on public.profiles;
create policy profiles_read_own_or_admin on public.profiles for select to authenticated
  using (id = auth.uid() or public.is_admin());

drop policy if exists profiles_update_own_or_admin on public.profiles;
create policy profiles_update_own_or_admin on public.profiles for update to authenticated
  using (id = auth.uid() or public.is_admin())
  with check (id = auth.uid() or public.is_admin());

-- a non-admin can edit their own row but never their role, status or club
create or replace function public.guard_profile_columns() returns trigger
language plpgsql security definer set search_path = public as $$
begin
  if public.is_admin() then return new; end if;
  if new.role <> old.role
     or new.status <> old.status
     or new.club_id is distinct from old.club_id then
    raise exception 'only an admin can change role, status or club';
  end if;
  return new;
end $$;

drop trigger if exists guard_profile_columns on public.profiles;
create trigger guard_profile_columns before update on public.profiles
  for each row execute function public.guard_profile_columns();

-- access requests: the applicant files their own, only the admin reads the queue
drop policy if exists appreq_insert_own on public.application_requests;
create policy appreq_insert_own on public.application_requests for insert to authenticated
  with check (user_id = auth.uid() and status = 'pending' and reviewed_by is null and reviewed_at is null);

drop policy if exists appreq_read_own_or_admin on public.application_requests;
create policy appreq_read_own_or_admin on public.application_requests for select to authenticated
  using (user_id = auth.uid() or public.is_admin());

drop policy if exists appreq_admin_update on public.application_requests;
create policy appreq_admin_update on public.application_requests for update to authenticated
  using (public.is_admin()) with check (public.is_admin());

-- every new auth user starts as a pending profile
create or replace function public.handle_new_user() returns trigger
language plpgsql security definer set search_path = public as $$
begin
  insert into public.profiles (id, email, full_name, role, status)
  values (
    new.id,
    new.email,
    coalesce(new.raw_user_meta_data->>'full_name', split_part(new.email, '@', 1)),
    'club',
    'pending'
  )
  on conflict (id) do nothing;
  return new;
end $$;

drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created after insert on auth.users
  for each row execute function public.handle_new_user();

-- the demo club
insert into public.clubs (name, name_ar)
select 'Al Ahly SC', 'الأهلي'
where not exists (select 1 from public.clubs where name = 'Al Ahly SC');
