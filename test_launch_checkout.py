"""Exercise the real Checkout SDK encoder without opening a Stripe session."""
import json
import hashlib
import hmac
import time
from urllib.parse import parse_qs
from unittest.mock import Mock

import pytest
from test_regressions import client, isolated, headers
import billing


@pytest.mark.parametrize('plan,code', [('monthly', 'FOUNDER40'), ('yearly', None)])
def test_hosted_checkout_brand_preserves_plan_and_access(client, monkeypatch, plan, code):
    stripe = billing.stripe
    original_version = stripe.api_version
    transport = Mock()
    transport.name = 'checkout-fixture'
    transport.request_with_retries.return_value = (
        json.dumps({'id':'cs_fixture', 'object':'checkout.session',
                    'url':'https://checkout.stripe.com/fixture'}).encode(), 200, {})
    monkeypatch.setattr(stripe, 'api_key', 'sk_test_fixture')
    monkeypatch.setattr(stripe, 'default_http_client', transport)
    monkeypatch.setattr(billing, '_PRICE_BY_PLAN', {'monthly':'price_m', 'yearly':'price_y'})
    monkeypatch.setattr(billing, '_resolve_promotion_code', lambda _: 'promo_fixture')
    r = client.post('/api/billing/checkout', headers=headers(), json={'plan':plan, 'promo':code})
    assert r.status_code == 200 and r.json()['promo_applied'] == code
    sent = transport.request_with_retries.call_args
    method, url, http_headers, body = sent.args[:4]
    assert method == 'post' and url.endswith('/v1/checkout/sessions')
    fields = parse_qs(body)
    assert http_headers['Stripe-Version'] == '2025-12-15.clover'
    assert stripe.api_version == original_version
    assert fields['branding_settings[display_name]'] == ['DJEZ1 LLC']
    assert fields['line_items[0][price]'] == [billing._PRICE_BY_PLAN[plan]]
    assert fields['subscription_data[metadata][reelcrate_plan]'] == [plan]
    assert ('discounts[0][promotion_code]' in fields) == bool(code)
    assert not billing.is_paying('dj@example.test')


def test_signed_subscription_events_grant_and_end_upload_access(client, monkeypatch):
    # Exercise the local webhook with an isolated account and no email or money movement.
    secret = 'local-checkout-fixture'
    monkeypatch.setattr(billing, 'STRIPE_WEBHOOK_SECRET', secret)
    welcomes = Mock()
    monkeypatch.setattr(billing, 'queue_email', welcomes)
    now = int(time.time())
    for kind, status, expected in [
        ('created', 'trialing', True), ('updated', 'active', True), ('deleted', 'canceled', False)
    ]:
        sub = {'id':'sub_fixture', 'customer':'cus_mock', 'status':status,
               'metadata':{'reelcrate_email':'dj@example.test', 'reelcrate_plan':'monthly'},
               'items':{'data':[{'current_period_end':now+86400}]}}
        payload = json.dumps({'object':'event', 'type':'customer.subscription.' + kind,
                              'data':{'object':sub}})
        signature = hmac.new(secret.encode(), f'{now}.{payload}'.encode(), hashlib.sha256).hexdigest()
        response = client.post('/api/billing/webhook', content=payload,
                               headers={'Stripe-Signature':f't={now},v1={signature}'})
        assert response.status_code == 200
        assert billing.is_paying('dj@example.test') is expected
        assert client.get('/api/auth/me', headers=headers()).json()['subscription_status'] == status
    assert welcomes.call_count == 1
