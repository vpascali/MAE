CREATE INDEX IF NOT EXISTS idx_discogs_artist_lower_name ON public.discogs_artist (lower(name));
CREATE INDEX IF NOT EXISTS idx_discogs_gm_group ON public.discogs_group_member (group_id);
CREATE INDEX IF NOT EXISTS idx_discogs_gm_member ON public.discogs_group_member (member_id);
